# v23 design and registration: is there a range of omega where the fully 16-bit scheme matches the mixed-precision scheme on N x N lattices? (2026-12-10)

**Status: registered, approved by the first author 2026-12-10 (minimal design at omega = 1.9, m = 1.15, no 1.8).**
The driver `scripts/v23_runs.py` and the analysis `scripts/v23_analysis.py` are committed with this note, before any
v23 run; nothing below changes after the first production record exists. §11 records the decisions.

**Frame.** The paper compares the two schemes on N x N lattices only at omega_A = 1.95, 1.98 and 1.99. At 1.95 the
mode-error ratio is 1.05 (95 % 1.01–1.09; FP16 1.02, BF16 1.13) and the field-error ratio 1.44 (1.39–1.49). This asks
whether, at a lower omega, both ratios fall within a margin of 1 fixed here, and what the paper may then say. The
paper is to grow by Table I rows and one or two sentences at most, and by nothing under the exit of §7.

## 1. Prior data (disclosed)

**No existing record answers the question.** Every record file under `results/` (53 `jsonl.gz`, the plain `jsonl`
and the summary `json`) was scanned for omega < 1.94. None holds an N x N run of the current scheme (delta-form
collision `proj`, correction `qcorr = qmass = 1`, SR) with or without its mixed-precision partner below 1.95.
What exists below 1.95:

- `scripts/dense.py`, `scripts/replicas.py`, `fp32_map.py` and the other early sweeps (omega 0.5–1.995): BGK in the
  sigma form, without the correction and without a mixed-precision partner. Not the current scheme.
- Single SR steps on 1 x 96 with `proj`, omega = 0.6–1.9 (v16 W) and 1.0, 1.9 with the mixed partner (v21b stage 3).
  These are points of Fig. 1: at omega = 1.9 both schemes sit on the store floor per step. They are kicks, not
  run-length errors, and they are not a test of this question.

**Already seen, and used in this design** (not v23 data; the criteria of §5 do not depend on them beyond what is
stated):

- The per-condition ratios at 1.95 (pooled records), 1.98 and 1.99 (v21b), recomputed with the estimators of the
  paper (pairs, `A.ratio`, `re_pool`):

  | omega | mode, all | mode FP16 | mode BF16 | field, all | field FP16 | field BF16 |
  |---|---|---|---|---|---|---|
  | 1.95 (24 conditions) | 1.05 | 1.02 | 1.13 | 1.44 | 1.46 | 1.41 |
  | 1.98 (18) | 1.41 | 1.12 | 1.75 | 1.58 | 1.57 | 1.58 |
  | 1.99 (14) | 2.00 | 1.28 | 3.14 | 1.76 | 1.72 | 1.80 |

- The measured loss exponent in nu, −1.87 ± 0.16 (`\vpNu`), used for the rough expectation of §3.
- Logged run times (`seconds` in every record) for the cost of §4.

## 2. Question

At omega = 1.9 (2 − omega = 0.1, nu = 8.77 x 10^-3, 2.05 times nu at 1.95), on N x N nodes with the delta-form
collision, the correction and SR, after one decay time: is the fully 16-bit scheme within a fixed margin of the
mixed-precision scheme (i) in the mode error and (ii) in the field error, in each format?

## 3. What the theory predicts at lower omega

- **Mode error: a prediction exists.** Sec. III predicts the mode error from the store floor,
  e_m = (4/3)^{1/2} eps [kappa_st / (4 pi^2 nu)]^{1/2}, the same for both schemes; the delta-form collision keeps the
  rest of its rounding out of the conserved moments (Fig. 1, on the floor at omega >= 1.9 per step). Where both
  schemes sit on the floor and the mean loss is small, the predicted ratio is 1 at any omega.
  - What makes the ratio depart at 1.98–1.99 is the mean loss of the fully 16-bit scheme. It is second order in the
    unit roundoff and grows as nu^-1.87, while the floor grows as nu^-1/2. Its share of e_m^2 therefore falls roughly as
    nu^2.7 when nu grows, a factor of about 7 from 1.95 to 1.9.
  - Rough expectation (extrapolation, not a registered prediction): the BF16 cells with the flow across, 1.20–1.65
    at 1.95, become about 1.03–1.11 at 1.9; the pooled BF16 ratio about 1.05; FP16 and the cells at rest about 1.
- **Field error: no prediction.** The paper says only that the excess lies in modes that neither kappa nor D records
  and that the correction leaves. No term of Sec. III gives its omega dependence.
  - Descriptive trend from §1: r_f^2 − 1 = 1.07, 1.49, 2.10 at 2 − omega = 0.05, 0.02, 0.01, about (2 − omega)^-0.42.
    Extrapolated, r_f ≈ 1.34 at 1.9, 1.26 at 1.8 and about 1.15–1.2 at 1.5. The field ratio also falls with N
    (1.58 → 1.29 over N = 24 → 96 at 1.95). This is a trend, not a theory, and it may fail either way.
- **Consequence for the design, stated before any run.** The likely outcome at 1.9 is "holds in the mode error
  only" (§6, outcome B). A field-error match at 1.9 would be a surprise against the trend.

## 4. Design

Runs are v21b G1 pairs (`v21b_runs._add` with `COR`, run by `v15_2_runs.one` unchanged): projected (delta-form)
collision, BGK rates, SR, the correction of total mass and momentum, U = 0.08, one decay time t = 1/(nu k^2), the
fully 16-bit arm and the mixed arm (`arith = "fp32"`) from the same start. Only omega, the block "V23", the salt
"v23k<k>" of run k and 32 replicas per run (as v21b and v22b) differ.

| omega | N | flow | formats | replicas per arm (runs of 32) | core-h nominal / pessimistic | wall, 6 workers |
|---|---|---|---|---|---|---|
| 1.9 | 24, 38 | rest, across (U_0y = 0.08) | FP16, BF16 | 256 (8) | 10.3 / 16.1 | |
| 1.9 | 66 | rest, across | FP16, BF16 | 128 (4) | 40.5 / 63.3 | |
| **total, minimal** | | | | 160 arm-runs, 12 conditions | **50.8 / 79.4** | **8.5–13 h** |
| option: 1.8 | 24, 38, 66 | rest, across | FP16, BF16 | as above | 24.0 / 37.6 | +4–6 h |

Rates: nominal 2.6 µs per node, step and replica, the median of the logged v21b/v22/v22b N x N runs; pessimistic 4.06,
the slowest logged. The logged rate does not depend on omega or N (2.0–4.1 µs over omega 1.95–1.99, N 24–96). Cost
per arm scales as N^4 R / nu. Longest single run: 66 x 66, 32 replicas, 1.3–2.0 h.

**Why these cells.**
- omega = 1.9: the first author's example, half the steps of 1.95, Re = U N / nu = 219, 347, 602 on N = 24, 38, 66.
  It is the nearest round value below 1.95 at which §3 expects the mode ratio to reach 1 in BF16 with the flow across.
- N = 24, 38, 66: the lattices of Table I at 1.98 and 1.99. N = 96 at 1.9 would add 45–70 core-h for a fourth lattice
  that no row needs.
- Rest and across only: the two flows of Table I. The flow across is where the departure lives. Along x is left out:
  no Table I row, and it does not change any sentence.
- Replicas: §9. Compute is cheap at 1.9, so the replicas are set by power at the expected BF16 value, not by cost.

**Check before the runs** (`v23_runs.py check`): the v21b G1 FP16 24 x 24 pair at 1.95 at rest is reproduced bit for
bit through the v23 spec builder and runner (as `v22_runs.check`); every v23 start is distinct and none is shared with
v21b, v22 or v22b.

## 5. Quantities and decision rule

**Quantities**, as in Sec. IV and `paper/scripts/v21_numbers.py` `v15_2_A`: for each condition c (format, N, flow), the
replicas of all runs of the cell are concatenated (replica-equal weighting, as `notes/v22pool-prereg.md` §1);
e_mode and e_field by `v15_1_analysis.Arm` (bootstrap s.e. over replicas, generator seeded by the crc32 of the label
"v23|format|N|flow|arm"); x_c = ln(e_16 / e_mix) with s_c = hypot of the two s.e. (`A.ratio`). The pooled ratio per
format is the random-effects centre and its 95 % interval from `v15_2_analysis.re_pool` over the 6 conditions of that
format, the estimator of `\vvPoolMrec` and `\vqFrec`. Run-level check, per error over the 12 conditions: x_ck of each
run k of 32 (the k-th pair), s_K = sd_k(x_ck) / K^{1/2}, f^2 = sum (K − 1)(s_K / s_c)^2 / sum (K − 1) with its chi^2
interval (as v22 check E). If f > 1.25 and the lower end of its 95 % interval is > 1, every s_c of that error is
multiplied by f before pooling. (On the 64 + 48 runs of v22b at 1.95 this gives f = 1.04 for both errors.)

**Margin m = 1.15** (approved; 1.10 was the alternative). For each format and each error (mode, field):

| verdict | condition on the pooled 95 % interval [L, U] |
|---|---|
| **equivalent** | 1/m < L and U < m, and no condition c has its own 95 % interval entirely above m |
| **departs** | L > m, or some condition c has its own 95 % interval entirely above m |
| **inconclusive** | anything else |

An interval entirely below 1/m is reported as such (the fully 16-bit scheme better); it counts as not equivalent.
The per-condition clause keeps a departure on one lattice (as BF16 across rising with N at 1.95) from being averaged
away.

**Why an equivalence margin.** "The interval contains 1" rewards scatter: the BF16 cells at 66 x 66 with 16 replicas
would pass almost any value. The margin fixes what "not distinguishable" means before the data.

**Why 1.15 rather than 1.10.** A mode-error ratio of 1.15 is 32 % more variance; 1.10 is 21 %. Applied to the 1.95
records, both margins give the same split (FP16 mode equivalent; BF16 mode and both field ratios not equivalent; BF16
mode is "departs" at 1.10 through the 66 x 66 cell with the flow across and "inconclusive" at 1.15), so neither is
tuned to 1.95. The choice matters at 1.9: the rough BF16 expectation of §3 is about 1.05. With m = 1.10 it passes with
probability about 0.4 at the replica counts of §4 (ln 1.05 + 1.96 x 0.025 is just above ln 1.10), so the verdict would
most likely be inconclusive by design. With m = 1.15 it passes with probability about 0.9 (§9). Any text prints
the ratio and its interval, as in the other rows, so a reader sees the actual size.

## 6. Outcomes and what each allows in the paper (at most)

"Holds" for an error means equivalent in both formats.

- **A. Holds in both errors.** Abstract, at most one sentence: "At omega = 1.9 (Re up to 600), the fully 16-bit scheme
  matches the mixed-precision scheme within 15 % in both the wave-mode and the velocity-field error." Sec. IV: two
  Table I rows (omega = 1.9; mode ratios, with the field ratios in the same rows only if the table gains a column,
  else one sentence) and one sentence with the pooled intervals.
- **B. Holds in the mode error only** (the expected outcome). At most: two Table I rows and one Sec. IV sentence, "At
  omega = 1.9 the mode-error ratio is within 15 % of 1 in both formats (FP16 a (..), BF16 b (..)); the field-error
  ratio is c (..)." The abstract may at most replace "comes close to it in the wave-mode error" by a bounded statement
  at 1.9; by default it stays unchanged, and adding it is the first author's decision.
- **C. Does not hold** (the mode error is not equivalent in some format, whether departs or inconclusive). **Exit:
  nothing enters the paper.** The record stays in `results/v23.md` and here.

**Exit, in full: nothing enters the paper if** outcome C; or the check of §4 fails; or any replica of a cell is
non-finite, or a cell is incomplete or missing (the cells are reported, no outcome); or the first author decides
after A or B that the gain does not repay the text. The paper is not changed to explain a C.

**Descriptive only (no verdict, nowhere a claim):** per-condition ratios; the field ratio against N; the trend of
both ratios over omega = 1.9, 1.95, 1.98, 1.99; e_m and e_f over e_tr; the mean loss and its z; f; the comparison
with the rough expectations of §3. The 1.95 records are not re-judged under the new rule in the text; their reading
under §5 is reported in `results/v23.md` as context.

## 7. The option omega = 1.8 (not run)

Declined by the first author on 2026-12-10; recorded for completeness. It would have used the same cells, rule and
outcomes, judged separately at 1.8. The trend of §3 gives r_f ≈ 1.26 there, so it is expected to
show "departs" for the field error too; its main yield would be the descriptive statement that the field ratio falls
with nu but stays above the margin. Not recommended for the minimal paper.

## 8. Threats

- **The easy regime.** Lower omega means higher nu, fewer steps, smaller roundoff (e_m scales as nu^-1/2 in both
  schemes) and lower Re (219–602). §3 predicts the mode result from the paper's own theory, so a referee may call it
  unsurprising. It is still worth a sentence only in A, or in B as Table I rows: it turns "comes close" into a bounded
  range and states where the scheme can be used. It is not worth an abstract sentence in B unless the first author
  wants the usable range there.
- **Reynolds number matters more than a point between 1.9 and 1.95.** The practical reading is "matches up to Re of
  about 600 at these lattices"; at fixed Re a lower omega needs a larger N. A point at 1.925 would only locate a
  threshold that for FP16 already lies at or above 1.95 and for BF16 depends on the flow. If A or B, the sentence
  states the Re reached, not an omega threshold. No intermediate point is proposed.
- **Roundoff below truncation.** At 1.9, the FP16 mode error is about 0.06–0.6 e_tr; the comparison is between
  schemes, not against e_tr, and the text says nothing new about e_tr.
- **Margin chosen after seeing 1.95–1.99** (disclosed). No 1.9 data exist; the margin is the first author's, fixed
  before any run. It was chosen knowing the rough expectation of about 1.05 for BF16 (§3), so the paper text, if
  any, prints the ratio and its interval as in the other rows rather than "within 15 %" alone.
- **Multiplicity.** Two formats x two errors, each judged at 95 %. "Holds" needs both formats, so the claim is
  conservative for equivalence.
- **Field error without theory.** The expectation of §3 is an extrapolation of three points; a surprise in either
  direction is reported as found.
- **Fixed U = 0.08, one wavelength, one decay time.** As in the rest of Sec. IV; v23 adds no new scope.

## 9. Power (scaled from the logged s.e., not simulated)

Per-condition s.e. of ln r_m at 32 replicas: 0.11–0.16 (N = 24, 38), 0.15–0.22 at 16 replicas (N = 66). (The
pooled 1.95 FP16 cells at rest on 66 x 66 and 96 x 96 hold 80 and 40 replicas, v21b 16 and 8 plus v22 64 and 32, as
the paper prints; the v21b column of the table in `notes/v22pool-prereg.md` §1 lists 32. The s.e. above are taken
from the v21b records at their recorded counts, and the rule of §5 counts the replicas the v23 records hold, so this
does not affect v23.) At 256 / 256 /
128 replicas: about 0.045 and 0.067, so the pooled s.e. per format (6 conditions) is about 0.020 without heterogeneity
and about 0.025–0.03 with the heterogeneity of 1.95 (Q = 23 on 11 dof in BF16).

| true pooled mode ratio | P(equivalent), m = 1.15, s.e. 0.025 | m = 1.15, s.e. 0.035 (half the replicas) | m = 1.10, s.e. 0.025 |
|---|---|---|---|
| 1.00 | > 0.99 | 0.96 | 0.94 |
| 1.03 | 0.99 | 0.88 | 0.75 |
| 1.055 | 0.93 | 0.69 | 0.39 |
| 1.10 | 0.43 | 0.25 | – |

The field ratio has per-condition s.e. of 0.02–0.03 at these counts; its verdict is set by its true value, not by
power. A field ratio of 1.34 (the trend) gives "departs" with probability about 1.

## 10. Runs

On the usual run host, CPU only, never GPUs: the CPU task-spooler socket, `nice -n 19`, at most 6 workers (4 if the
load is above 14), longest first, one job, not moved to the head of the queue. First `check`, then one smoke pair
(FP16 24 x 24 rest, 32 replicas, salt "v23smoke", counts only); a failure of either stops v23 before production. Records `results/v23_runs.jsonl.gz`; analysis
`results/v23.md`, `results/v23.json`. Nothing is written to `paper/`.

## 11. Decisions of the first author (2026-12-10)

1. Start v23 at omega = 1.9 with the minimal design: **yes**.
2. The margin: **m = 1.15**.
3. Under outcome B the default stays: Table I rows and one Sec. IV sentence, abstract unchanged; whether to add a
   bounded clause to the abstract is the first author's call after the result.
4. The option omega = 1.8: **not run**.

## 12. Closing (2026-12-11)

Outcome B (`results/v23.md`): the mode error is equivalent in both formats at omega = 1.9, and the field error departs. The
first author decided that the result does not enter the paper (the exit of §6); no paper file was changed.
