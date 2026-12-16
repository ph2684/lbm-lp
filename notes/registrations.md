# Registrations behind the v13 manuscript

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


Moved from Appendix B and Table I of the v13 draft (the paper keeps only the statement that predictions and criteria
were committed before the runs they govern, pointing here). The table is regenerated as `paper/tab_v13_reg.tex` by
`paper/scripts/v13_numbers.py`. `notes/registered-verdicts.md` holds the verdicts up to manuscript v10; those of v13
onward are in the per-block notes and in the results files that each section below names.

## Commits pushed before the runs they govern

| registration | commits |
|---|---|
| variance law | c7a7258, 45d439b |
| counterexamples | dc99bbf, d1bac4e, 324eca7 |
| collisions (v11) | c6d4080, 9f0e6ce |
| increment collisions | 5ee540a |
| walk law | 8ffd789 |
| adversary's attacks on the walk law | `notes/v13-drift-counter-prereg.md` |
| square lattices | dd7c18e |

## Deviations

- The projected increment was first registered without the factor 2 of Eq. (4) of the paper.
- The rounding-toward-zero sums of the column kernels lacked the error-free correction until v12 (coefficients
  changed by at most 1.4 %).
- The non-equilibrium measure of the increment collisions and two post hoc controls of the adversary are marked in
  the notes.

## Criteria that bear on the claims of the paper

Number per registration, and every one that failed or was inconclusive with its value; the others concern objects
the paper does not use.

| registration | n | failed or inconclusive |
|---|---|---|
| variance law | 10 | N_y scaling of the scatter, 78 % of lines; omega scaling, 62 % of lines; N_y scaling, 83 %, 78 %; linear theory at BF16, omega ≥ 1.9; mean beta (projection on sin ky) at U Δt/Δx = 0.08; long-time floor |
| counterexamples | 5 | law on oblique waves, 3/6; RtN threshold lower in two dimensions; lattice rotation, 4/6 |
| collisions (v11) | 7 | – (two of them, RtN thresholds, carry no verdict by design) |
| increment collisions | 13 | momentum per step, 135/140; TRT over a decay time inconclusive, 68 % in band; rounding toward zero with Lambda = 1/4 rates at omega = 0.6; the corner removed by an increment collision (falsified) |
| walk law | 16 | phase variance, 47/60 (80 % registered); walk removed, BGK residual 0.09–0.23 rad; linear equilibrium, BGK Var J_y / sum D = 1.97–3.51; compensated store, 3/6 |
| adversary | 7 | walls: law holds (falsified); forcing: projected inconclusive; RtN: walk present; Taylor–Green vortex (falsified); t^3/2: slope 1.22–1.31 (bound 1.2) |
| square lattices | 5 | – (`notes/v13-square.md`) |

# Registrations behind the v14 manuscript

The v14 manuscript keeps the v13 registrations above and adds the blocks below (registration
`notes/v14-highomega-prereg.md`, results and verdicts `notes/v14-highomega.md`, analyses `results/v14*.md`). In each
block the predictions and criteria were pushed before the runs, and the analysis script was committed before the
results.

## Commits pushed before the runs they govern

| block | prereg section | commit | what it tests |
|---|---|---|---|
| R | §2 | c51f2d3 | kick variance of BGK along the 16-bit trajectory |
| Q | §3 | c51f2d3 | restoring the total momentum, fully 16-bit arithmetic, at rest |
| P | §7 | dc895c6 | FP32 arithmetic with one 16-bit store (the control) |
| S, T, B | §8 | 6bc085e | the correction in the control; the RtN store; round-off against truncation error |
| U | §9 | 1c14717 | a uniform mean flow in the control: RtN store against SR store |
| V | §10 | ddd0229 | fully 16-bit arithmetic against the control: RtN and SR with the increment collision, the correction, single steps, 2 − omega = 0.0020 |
| W | §11 | 22af57c | TRT with the odd rate stored as the small number against the form run so far: single steps, phase error against the store floor, the RtN store, a mean flow, 2 − omega ≤ 0.002 |

Not registered (post hoc, marked so in the notes): the diagnosis of the instability of the double-precision scheme
and of the blow-up on 1 × N_y at 2 − omega ≤ 2e-4 (`notes/v14-diagnosis.md`); the first observation of the bias of the
RtN store with a cross-flow in block B (registered afterwards as block U).

## Deviations

- Blocks S, T, B: the truncation record is matched by the nearest 2 − omega (block Q had used omega rounded to four
  decimals), and the extrapolated lattice size is not printed where the fitted exponent is negative; both after the
  results, neither touching a criterion.
- Block V: a lookup compared the rounding label in two spellings; fixed after the results, no criterion touched.
- Block T uses FP16 38 × 38 where v13's FP16 lattice is 66 × 66 (cost); stated in the registration.
- The high-omega main design (2 − omega ≤ 2e-3 over many flow-through times) was not registered and not run, by
  decision of 2026-11-16.

## Criteria: every one that failed, with its value

| block | criteria | failed, or prediction wrong |
|---|---|---|
| R | R1–R3, F_R | R1 for BGK: growth of the kick variance in the registered band at 3 of 5 (two at 1.29 against 1.3) |
| Q | Q1–Q5, F_Q | Q3 part b: adding the correction by RtN registered as at least 1.5 times worse than by SR; measured 0.96, 1.16 |
| P | P1–P7, F_P | P4: walk law in the control within 0.8–1.25 at 3 of 5 (1.26, 1.32 at 66 × 66); P6 and P7 (e): the RtN store registered to stall the wave, it does not; P7 (b): control over fully 16-bit increment collision 0.66, below the band 0.7–1.4 |
| S | S1–S5, F_S | – |
| T | T1–T7 | T5: the FP16 fully 16-bit RtN reference on 1 × N_y is wrong but not stalled by the registered measure; T6: TRT at Lambda = 1/4 with a RtN store stalls on 1 × N_y |
| B | B1, B2 | – (the outcome registered as "map irrelevant" did not occur) |
| U | U1–U11, F_U | U2: FP16 lag 1.2 times the SR spread, registered ≥ 2; U3: common loss of momentum at 10 of 12 (not in FP16 along x); U5: FP16 over BF16 loss 0.07–0.17 in eps, registered 1/4–4 (the registered mechanism is not established); U10 (ii): R ≤ 3 for the corrected control at 8 of 9 (3.98) |
| V | a (outcome rule), Vb1–Vb4, Vc1–Vc2, Vd1 | Vd1: a general gap at 2 − omega = 0.0020 was predicted; ratios 0.85, 0.98, 0.95, 1.31. Part a: registered outcome (i) met at its threshold, 8 of 12 conditions with a mean flow, all of them BF16 |

## TRT: the old form of the odd constant and its remeasurement (block W)

The two-relaxation-time collision "at Lambda = 1/4" of the registrations above was run with the odd constant stored as
fl(omega) (effective Lambda 0.21–0.27 in BF16, 0.248–0.256 in FP16; `results/v14W_consts.md`); v14 was frozen with
those results flagged. This concerns: increment collisions (v13), "TRT over a decay time", "momentum per step" and
"rounding toward zero with Lambda = 1/4 rates"; square lattices (v13), the TRT points of the law; block P, P5; block T,
T1, T4 and T6; block U, U11; and every row with the rates `l4` of another collision.

Block W (`notes/v14-highomega-prereg.md` §11, registration 22af57c, analysis 08ac5ba committed before it, kernel arm
and exact-arithmetic test a185e1d) measured the well-conditioned form, odd rate stored as fl(2 − omega), with the old
form rerun beside it. Results `results/v14W.md`, notes `notes/v14-highomega.md` section W.

| block | criteria | failed, or prediction wrong |
|---|---|---|
| W | Wa1, Wa2, Wb1, Wb2 (two parts), Wc1, Wc2, Wd1, We1, We2 | – |

Artefact rule of the registration (the new form leaves the band of its criterion or flips a qualitative outcome): no
band was left; one outcome flipped, as predicted (We1): in double precision at 2 − omega = 0.002 with BF16 constants
the old form, which has no odd relaxation there, goes non-finite and the new form is stable.

What the manuscript uses after block W, and what it no longer uses:

- TRT in the text is the well-conditioned form only; its numbers are the macros `\vz...` of
  `paper/scripts/v15_numbers.py`, all from `results/v14W.json`.
- Not remeasured in the new form and removed from the text and figures: the kick variance of TRT over a decay time on
  1 × N_y (v13 M3) and its sampled kappa (Fig. 1(b)); the TRT points of the walk law on N × N (v13 square) and the TRT
  replicas of the first walk test (v13d T1, 28 of 112 runs). The law count on N × N is now for the increment collisions
  (9 of 10; with the five old-form TRT points it was 14 of 15), and the correlation of the first walk test is
  recomputed over the 84 runs without TRT (0.996 over 5376 replicas; registered, with TRT: 0.997 over 7168).
- The increment collisions with the rates `l4` (old form) no longer enter the ranges of the increment collisions
  (`paper/scripts/v13_numbers.py`): BGK over increment kick variance 67–88 (with them: 51–92), over a decay time
  52–151 (35–161), kappa 0.13–0.17 (0.12–0.20), momentum per step 0.35–0.39 eps (0.31–0.39).
- The notice on the tables that hold old-form rows is written by `scripts/trt_notice.py`.

## v15.1 (revision of v15 after four mock-referee reports)

Registration `notes/v15.1-prereg.md`. Blocks A–E: registered in commit d2ec358 and b35912f (pushed as
`notes/v16-prereg.md` before the production run; renamed without a change of content in c41329d). Block F (section 8):
registered in d451640, pushed before its production run, after the results of blocks A–E. Results `results/v15_1.md`,
`results/v15_1_multi.md`; outcome by referee point `notes/v15.1-review-check.md`.

Failed criteria, each named in the manuscript where its result is used: A6 (with a mean flow across the wave the
corrected mode error grows as N^1.0); C1b (stagnation from the RtN-rounded state, predicted, did not occur); C3 (i)
(the correction leaves 14.5 % of the lag under RtN in FP16; a tenth registered); C3 (iii) (corrected RtN in FP16 up to
2.5 times the mode error under SR; at most two registered); D2 (one of eight ratios with the FP32 sum at 0.70, below
0.75). D1 (i) and (iii) failed because the test was invalid (the wave is unstable in a box of two or four wavelengths at
that Reynolds number); block F repeated it with a stable wave and all of F0–F5 passed. `results/v15_1_post.md` holds two
readings made after the results and not registered.

Blocks G, H, M (section 9 of `notes/v15.1-prereg.md`; the mean amplitude deficit and the total mass): registered in
bc35317, pushed before the production run (pushed, then queued, both stamped 2026-11-18 10:33:36 JST), after the results
of blocks A–F. Results `results/v15_1_mech.md` (23 runs, 5.0 core-hours). Failed: G4 (the excess field variances of
the five groups of operations sum to 0.64, registered 0.8–1.25); H3 (exponent of the amplitude loss in nu −1.996 ±
0.13, registered −4 to −2); H4 (exponents in U and U0y sum to 0.67, registered 1.3–2.7); H5 (the candidate law in the
field error holds at 11 of 15 arms, 80 % registered); M3 (mode error with the mass restored 2.003 times that at rest
on 66 × 66, at most 2.0 registered); M4 (field error 0.897 of that with the momentum alone on 66 × 66, 0.9–1.1
registered). Passed: G1, G2, G3 (with its prediction), G5, H1, H2, M1, M2. `results/v15_1_post.md` sections 3 and 4
are readings of the records of blocks A and B made before this registration and not registered.

Section 10 of `notes/v15.1-prereg.md` (the corrected arms again with the correction of the total mass and the total
momentum, after the first author's decision that the scheme of the paper restores both; criteria of blocks A–D, F, G, H
with their bands, and N1–N5): registered in 63d4c96, pushed 2026-11-18 14:15:11 JST; production queued 14:15:44 JST
(tsp jobs 147 and 148, started at once), with the code of that commit. The commit message of 63d4c96 calls the section
a draft; its content is the registration, unchanged since. Finished 18:48 JST; 96 runs, 31.9 core-hours (estimate
32.7), no non-finite replica; six arms taken from block M (the same runs bit for bit). Results `results/v15_1_mass.md`,
`v15_1_mass_multi.md`, `v15_1_mass_mech.md`, `v15_1_mass_cmp.md`. Failed with mass and momentum: A3 (4 of 34 single
means of the amplitude error beyond three standard errors, two allowed; 15 of 16 pairs agree), A5 (amplitude scatter
0.63 and 0.70 of the law on the two lattices of 96 nodes, 0.8 registered), C3 (i) (12.1 % of the lag left in FP16
under RtN), C3 (iii) (corrected RtN in FP16 up to 7.5 times the mode error under SR), H3 (exponent in nu −1.88 ± 0.13,
registered −4 to −2), H4 (velocity exponents sum to 0.51). Passed: A1 (equal: 1.10 [1.03, 1.17]), A2, A4, A6 (failed
with the momentum alone), B1–B5, C3 (ii), C4, D2 (failed with the momentum alone), F0–F5, G1–G5, H1, H2, H5, N1–N5.
Predicted wrongly: A3 and A5 (to pass), G4 and H5 (to fail). The verdicts with the momentum alone, above, stand as the
record of the first runs; M3 and M4 are superseded by N3 and N4.

## v15.2

`notes/v15.2-prereg.md` (blocks R: RtN with a correction that acts, with the order of the nodes checked; S: the SR mean
loss against N; Q: conserving synthetic noise in the double-precision scheme; Z: the 32-bit totals and gradual
underflow; with the rule that decides the wording of the third condition and of the contrast between RtN and SR):
registered in 7c65dee, pushed 2026-11-18 21:03:46 JST, after the review check `notes/v15.2-review-check.md` and before
any production run of `scripts/v15_2_runs.py`. Production with the code of that commit (kernels cached by
`scripts/v15_2_kern.py compile` and verified against four committed records before the push): tsp job 154 (blocks R,
Q, Z) started 21:05:04 JST, job 155 (block S) queued behind it; the FP32 sum scan (Z2, no time stepping) as job 156.
The analysis script was written while the runs went and committed before their records were read; its commit is given
with the results.
Finished: job 154 at 22:14:09 JST (blocks R, Q, Z, 28 runs), job 155 at 00:14:28 JST on 2026-11-19 (block S, 13 runs);
41 runs, 17.6 core-hours (estimate 25.7 at the old rate), no non-finite replica; peak PSS of a whole job 0.35 GiB (R,
Q, Z) and 0.52 GiB (S) over the parent and six workers. The FP32 sum scan (Z2) ran as job 156. The analysis script
(696d60a, committed before any record was read) was changed twice after the records of R, Q, Z were read, without
touching a criterion: a block without records is skipped (to read R, Q, Z before S finished), and the per-arm values
of block R are written to the json for the numbers of the manuscript. Results `results/v15_2.md`, `results/v15_2.json`.
Passed: R1, R2, R5, R7, Q1 ("stands", as predicted), Q2, S1 ("grows", as predicted). R3: "biased" (4 of 6), so the
third condition reads "SR is needed with any collision". R4: grows as the RtN bias at rest in both formats. Failed:
R6 (decay rate over the second half 1.13 of the companion's, band 0.9–1.1: the wave over-damps, it does not stagnate;
mean loss 11.9 %, predicted 13 ± 5 %), Z1 (FP32 node-after-node sums on FP16 66 × 66: mode error 2.16 times that with
double sums), Z3 (predicted wrongly: flush-to-zero raises the residual defect to 6 eps and theta_rms 1.7-fold, below the
registered 20 eps or 2 times). S2: unresolved for the control along x and for the 16-bit arm across the wave. Wording of
the contrast by the registered table: "the mean loss under SR grows with the lattice size too, more slowly than the
bias of RtN" (S1: p = 0.80, 95 % interval 0.35–1.27). One inaccuracy of the registration: the parenthesis of R2 lists
OA 38 × 38 among the conditions with a v15.1 reference; v15.1 had C3 at 38 × 38 only at 2 − omega = 0.0501, so R2 was
applied, as its text says, at every BF16 condition that has a reference (five).

## v16

`notes/v16-prereg.md` (blocks L: the corrected scheme on 1 × N; M: the mass lag with a flow along y; R: RtN on 1 × N;
W: single SR steps at U = 0.08), with `scripts/v16_runs.py` and `scripts/v16_analysis.py`: registered in 8ef462c,
pushed 2026-11-19 16:54:27 JST, after the bit-identity check against two v15.1 C1 records and the smoke test (tsp job
158) and before any production run. Changes from the stage-1 draft are listed in the registration (uncorrected arms at
N = 192 left out; M3 removed as already decided in double precision; R2 loosened to "≥ 0.5 of the companion's rate";
references and pooling named). Production with the code of that commit: tsp job 159 (W, R, M) 16:54:49–17:15:11 JST,
job 160 (L) 17:15:11–18:36:47 JST; 124 runs, 9.4 core-hours (estimate 13.5), no non-finite replica, peak PSS of a job
0.28 GiB over the parent and six workers. The analysis script was not changed after the records were read. Results
`results/v16.md`, `results/v16.json`; claims `paper/v16-claims.md` (not in this public snapshot).

Passed: L1–L7, M1, M2, R1–R4, W1, W2. Failed: W3 (mixed-precision BGK over the exact store floor within 0.9–1.25 at
64 of 112 values, 80 % registered; 0.55–1.07 from the equilibrium start, 0.78–1.17 at λt = 0.6).

## v17

`notes/v17-prereg.md` (blocks G: which half of the 16-bit sums carries the mean amplitude loss; N: N × N nodes at
2 − ω = 0.0101 and at N = 66, FP16, flow along x, fully 16-bit and mixed precision; U: a quarter of the wave amplitude;
L: 1 × 24 nodes with replica counts that resolve a mean of 0.3 %), with `scripts/v17_runs.py` and
`scripts/v17_analysis.py`: registered in 10cdd2c, pushed 2026-11-20 14:48:02 JST on the v16 branch (`claude/v16-line-09e7db`,
after v16 was merged; the commit stays there) and carried unchanged to `claude/v17-amp-loss` as 7e84998, after the self-test of the split
kernel and the smoke run on the run host (tsp jobs 161, 162) and before any production run. Estimate 29.1 core-hours.
Production with the code of that commit: tsp job 163 (G, U, L) from 14:48:58 JST, job 164 (N) after it.
Job 163 ran 14:48:58–15:36 JST (4.5 core-hours). Job 164 (N) started 15:36 and was killed by hand at 15:49, before
any N record, after a wrong reading of the parent's memory. It was requeued as job 165 with 844bd89, which compiles
the split kernel in the parent only when a run uses it and leaves kernels and results unchanged. Job 165 ran 15:49:43–18:39:00
JST (16.6 core-hours). Total about 22 core-hours with the lost 13 minutes of job 164. 69 of 69 records; analysis
read the records first at 18:40 (`results/v17.md`). Memory (proportional set size, sampled every 10 s): job 165
peaked at 1.65 GiB over the parent and 6 workers, the parent 1.11 GiB while it compiled alone and 0.29 GiB after
the fork; job 164 had reached 2.56 GiB, its parent 2.01 GiB. Both are above the 1 GiB per job of the run host.
In the arm BF16 24 × 24, 2 − ω = 0.0101, at rest, every replica of both schemes diverged within 0.2 decay times,
and 16 of the 32 double-precision companions as well; N3 is not evaluable there (no L), which the script prints as FAIL.

## v18

`notes/v18-prereg.md` (the Taylor–Green vortex with the present scheme, fully 16-bit against mixed precision, FP16 and
BF16, N = 24, 38, 66, 2 − ω = 0.0501, U = 0.02, with seed-only controls), with `scripts/v18_tgv.py` and
`scripts/v18_analysis.py`, on `claude/v18-tgv` (PR #50), after the self-test and the smoke run on the run host (tsp
job 166) and before any production run. Estimate 5.6 core-hours.

- Registration pushed 2026-11-20 19:56:11 JST (commit 7147d5b). Production run tsp job 167 on host B, 19:56:24–21:03:27
  JST, 6 workers, 4.8 core-hours, peak memory 0.47 GiB (proportional set size over the parent and 6 workers).
- Result (`results/v18.md`): all 6 pairs stable (seed-only growth 0.25–0.31); T1 and T2 "as on the shear wave" in both
  formats (mode 0.99 and 0.96, field 1.48 and 1.42 in BF16 and FP16; pooled 0.98 and 1.45); T3 none; T4 pass. The
  first row of section 5 applies; the abstract is unchanged.
- Erratum to the labels: the condition is 2 − ω = 0.0501467 (OB); "0.0101" for the third condition in earlier notes
  is 2 − ω = 0.0100000 (om = 1.99). Every run, its companion and the mixed-precision run use the 16-bit-rounded
  constant of its format (BF16 0.050048828125, FP16 0.050140380859375 here).

## v19

`notes/v19-prereg.md` (seed-only stability controls of the 15 N × N conditions at 2 − ω ≤ 0.020 that the text quotes,
plus the reference that diverged in v17; criterion S1–S4 with growth over the second half of the run), with
`scripts/v19_stab.py` and `scripts/v19_analysis.py`, on `claude/v19-stab`, after the self-test and before any production
run. Estimate 1.94 core-hours.

- Registration pushed 2026-11-20 22:08:56 JST (commit 7112555). Run tsp job 168 on host B, 22:09:24–22:21:42 JST,
  6 workers, 0.36 core-hours (estimate 1.94), peak memory 0.23 GiB (proportional set size over the parent and 6 workers).
- Result (`results/v19.md`): the reference (BF16 24 × 24 at rest, 0.010) is lost at 0.25 decay times, so the controls
  hold; all 15 quoted conditions are stable (S2 0.30–0.47, S4 0.16–0.88). The first row of section 5 applies.

## v20

`notes/v20-prereg.md` (the Reynolds stress of the roundoff noise against the mean loss, blocks M and U; the late
seed-only energy, block S; the test of the existing spectral records, section 5), with `scripts/v20_runs.py` and
`scripts/v20_analysis.py`, on `claude/v20-loss`, after the self-test and before any production run and before the
analysis of section 5. Stage-0 inventory `notes/v20-loss-records.md` (`scripts/v20_inventory.py`). Estimate 4.5 core-hours.

- Registration pushed 2026-11-20 23:21:40 JST (commit f4cf6df). Run tsp job 169 on host B, 23:21:50–00:23:47 JST,
  6 workers, 2.4 core-hours (estimate 4.5), peak memory 0.30 GiB over the run (the compilation in the separate warm
  step reached about 4.4 GiB in one process).
- Result (`results/v20.md`, `results/v20_spectra.md`): M named (P/L 0.95 and 1.12 for the fully 16-bit scheme, 0.71 for
  the mixed-precision scheme on 38 × 38, the unresolved mixed-precision loss on 24 × 24 within two standard errors);
  the spectra track (K2 spread 3.9, scheme ratio 1.48, both inside their bands at the edge); U closer to the trend
  (R_U 3.28 against 3.54 and 5.22), so the 24 × 24, 0.010, U = 0.08 values leave the ranges and Fig. 5(b); S slow: a
  grid-scale component (n² > 40) does not decay over 4–6 decay times (rate below 1e-5 νk²).

## Amendment (2026-11-25): the v20 consequence for the 24 × 24, ω = 1.99, U = 0.08 point was reversed

The v20 entry above records the consequence that `notes/v20-prereg.md` §8 registered for criterion U. R_U was closer to
the trend, so the 24 × 24, 0.010, U = 0.08 values were to leave the ranges and Fig. 5(b). Commit 6f6acc9 (2026-11-21
00:28 JST) applied that consequence. Commit 4edf3cd (2026-11-21 10:00 JST, v20.1) put the point back in the fits, the
ranges and Fig. 5(b), and quotes both fits (−1.99 ± 0.07 with it, −1.77 ± 0.09 without). The trigger was mock referee
B of v20, point M1. The referee argued that the decision was taken after the data were seen, since both fits were in
the stage-0 inventory before criterion U was written. The referee also argued that the criterion is circular, because
the trend it compares against is the fit that leaves the judged point out, and that the condition is stable with the
flow across in double precision. The orchestrator session made the reversal a required change. The first author had
not ruled on it. Until now the reversal was recorded only in `notes/v20.1-referee-response.md` (not in this public snapshot) (referee B, M1) and the
cover letter, and `results/v20.md` keeps the registered verdict. The v20 entry above is left as written. The treatment
of the point is put to the first author in `notes/v21-prereg.md` §6.

Ruling (2026-11-25): before any v21 run, the first author ruled that the point is kept as one of the lattices at
ω = 1.99, with both fits quoted. This sets aside the v20 consequence above (`notes/v21-prereg.md` §6, ruling).

## v21 (first design, increment-form MRT): registered, prepared, cancelled before production

`notes/v21-prereg.md` as registered (blocks A–H with the increment-form MRT, `irb`, except block H), with
`scripts/v21_runs.py`, on `claude/v21-design-0dbaca`.

- Registration pushed 2026-11-25 10:24:18 JST (commit dd2b453). The code on the run host is a copy of that commit.
- tsp job 208 (warm, verify, smoke) started 10:25:06 JST, 6 workers. Compile step (`v15_2_kern.py compile`, one
  process): 7 min 28 s, maximum resident set size 9.06 GiB. That is above the 4.4 GiB the first author approved; it was
  measured after the fact, so no run was stopped because of it. Warm: 0.17 GiB. Verify: five committed records
  reproduced bit for bit (v16 L FP16 1 × 16 pair, v16 R BF16 1 × 24, v15.1 mass A FP16 24 × 24 pair). Smoke: 6 of 56
  records written (66 × 66 at ω = 1.99, `irb`, 4 replicas, no non-finite replica), peak PSS 0.28 GiB over the parent
  and 6 workers.
- 2026-11-25 10:40:48 JST: job 208 killed during the smoke. The first author changed the design to the projected
  collision throughout (relayed by the orchestrator session), so the `irb` runs of this design are not to be made. The
  production job was never queued. The smoke records stay on the run host, marked cancelled. They are not v21 data and
  are not committed.
- Amendment fb11974 (10:39:39 JST, before any H run): v13 block E is now known (`notes/v21-prereg.md` §3, §5 H).

The redesign is registered separately (`notes/v21b-prereg.md`). `notes/v21-prereg.md` stays as registered.

## v21b (the projected collision throughout, clean design)

`notes/v21b-prereg.md` (design, kernel check, predictions; rulings and corrections in its §9) with
`scripts/v21b_runs.py`, on `claude/v21-design-0dbaca`.

- Registration: f305325 (design, pushed 2026-11-25 10:47:26 JST). Rulings and driver: 4e5cbac, pushed 11:03:57 JST,
  before any run of this design.
- Code on the run host: the existing copy of dd2b453 (`notes/v21` above), with only `scripts/v21b_runs.py` (from
  4e5cbac) and `tests/test_colx_exact.py` added. Nothing is compiled. The copy was made by `git archive` on a Windows
  checkout, so its files carry CRLF line endings. With the CR removed, the sha256 of each of its 124 files under
  `scripts/`, `src/`, `pyproject.toml` and `uv.lock` equals that of the blob of 4e5cbac (`results/v21b_hashes.txt`;
  list digest 6a0a1807…02e3). Kernel sources: `scripts/v15_2_sqc.py` 6749d5a4…89c6, `scripts/v15_2_kern.py`
  fbe8f047…00e4, `scripts/v13_square.py` 86c6b45a…2e63, `scripts/v13_counter.py` 210968cb…a57c,
  `scripts/v14_highomega.py` e2175c5a…2b17, `src/lbmlp/fast.py` 1fa1fd5c…61da. Driver `scripts/v21b_runs.py`
  39acc82e…bff (LF as committed).
- The compile peak of job 208 (9.06 GiB against the approved 4.4 GiB) stays recorded above as an overrun.
- tsp job 209 (stage 0) 11:05:43–11:12:42 JST, single process. Rate (one process, 0.1 decay time): proj 1 × 96
  1.73 µs, BGK 1 × 96 1.20 µs, proj 24 × 24 2.03 µs per node, step and replica. The largest ratio to the registered
  estimate is 0.65, below the stop at 1.5. Peak RSS 0.18 GiB. Verify: v15.1 mass B proj (BF16 24 × 24), v16 R
  (BF16 1 × 24) and v16 W proj (FP16 1 × 96) were reproduced bit for bit. **The new check of the mixed-precision
  proj arm failed**: after 40 steps the defects of the total mass and of J_x and J_y were 2.41, 3.28 and 1.63 ε,
  against the bound of 1 ε written in the driver. The job stopped there (no pytest, no smoke). Stage 1 (job 210)
  was skipped by its dependency, and no production run started.
- Diagnostic, not a run of the design (job 211, `scripts/v21b_diag_mix.py`, `results/v21b_diag_mix.txt`, 8 seeds,
  largest defect after 40 steps): proj mixed 2.2–4.6 ε, irb mixed 2.8–4.6 ε, proj fully 16-bit 1.5–11 ε, irb fully
  16-bit 1.8–6.6 ε. The mixed proj arm leaves the same defect as the mixed irb arm behind every published
  mixed-precision number. The bound was wrong, not the arm. The correction is added by SR, so its own rounding leaves
  a few ε in the totals each step. The mixed proj and irb arms also give identical defects at 7 of 8 seeds: with one
  rate both collisions are BGK in exact arithmetic, and their FP32 difference rarely survives the BF16 SR store. So
  the check's second condition (proj mixed differs from irb mixed) is not a valid test either. Per the rulings, the
  work stops here; the correction of the check is put to the first author.
- Amendment d65167a (pushed 2026-11-25 11:19:24 JST, approved by the first author): the corrected check of the mixed
  proj arm and the registered prediction that the mixed proj partners equal the mixed irb records
  (`notes/v21b-prereg.md` §10). The driver on the run host was replaced by that of d65167a (sha256 91cd3ac8…916b);
  no other file changed. The outputs of the first stage 0 attempt are kept as `v21b-s0-try1`.
- tsp job 212 (stage 0 again, driver d65167a) 11:19:45–11:53:57 JST. Rate (one process): proj 1 × 96 1.69 µs,
  BGK 1 × 96 1.15 µs, proj 24 × 24 1.88 µs per node, step and replica (largest ratio to the estimate 0.61). Verify:
  the three committed records again bit for bit. Mixed proj check passed: mixed proj 2.2–4.6 ε, mixed irb 2.8–4.6 ε,
  with the same values as job 211. `tests/test_colx_exact.py`: 36 passed. Smoke: 405 of 405 arms (every arm of both
  stages, 4 replicas, 1/20 decay time; G4 first chunks only), no non-finite replica, peak PSS 0.43 GiB over the parent
  and 6 workers. Peak RSS of the rate and verify processes: 0.18 and 0.27 GiB.
- tsp job 213 (stage 1, 234 runs, 173.5 core-h at the registered rates) started 11:53:57 JST, 6 workers, longest
  first. It is not moved to the head of the queue.
- Stage 3 (`notes/v21b-prereg.md` §11.10, approved 2026-11-26 as recommended; commit e1abdd1, before any record of
  stage 1 was read). New driver `scripts/v21b_s3.py` (sha256 a6daa810…31e9) added to the run-host copy, with a new
  run-host shell for stage 3; the stage 1–2 driver on the run host is unchanged (sha256 91cd3ac8…916b), and no other
  file changed. 240 runs, 113.2 core-h nominal. tsp job 214 (the stage-3 smoke: 134 runs, `ulimit -v` 4 GiB, 2
  workers, fails on any compile or a changed numba index) is queued behind job 213, so that no more than 6 workers
  run at once. Stage 3 itself is queued behind stage 2 when stage 2 is queued.
- Stage 1 closed (tsp job 213, 2026-11-25 11:53:57 – 2026-11-26 13:22:35 JST): 234 of 234 runs, 152.9 core-h summed
  over the runs (0.88 of the estimate), peak PSS 0.48 GiB, no replica lost. origin/main merged (6f5342f, no
  conflict). Analysis `scripts/v21b_s1_analysis.py` committed (cb29b07) before any record was read; verdicts in
  `results/v21.md`. Failed or missed: D1 at 2 of 12 cells, H1 (BGK under RtN does not stagnate at FP16 N ≥ 48),
  H2 read as "not stagnant at 1.95". None is a stop condition of §9 ruling 4. Stage 2 is queued as tsp job 215.
  Stage 3 is job 216, which runs only after job 215 ends well and only if the stage-3 smoke log (job 214) ends
  with exit 0.
- Stage-3 smoke passed (tsp job 214, 2026-11-26 13:22:35–13:38:20 JST). The stage 1–2 driver and specs hashes are
  unchanged. 240 stage-3 runs share no key with stages 1–2, and every G11 proj cell is covered once (10 new, 8 from
  G3). All 134 of 134 smoke runs were recorded, none lost a replica, and none compiled, in the parent or a worker.
  The numba index files are unchanged, and the peak RSS was 0.17 GiB. Stage 2 (job 215) started at 13:38 JST.
- Phase 3, stage-1 part (2026-11-27, on request while stage 2 runs). `paper/scripts/v21_numbers.py` writes
  `paper/v21_numbers.tex`, the macros that the stage-1 records fully determine, with the estimators of their older
  generators. It holds 74 pending macros and three cell-set counts (`\vwMassN`, `\vqRfRestMN`, `\vqAlongN`).
  `paper/scripts/v21_figures.py` redraws Fig. 3 and Fig. 4 from the projected collision. The pooled pair factors keep
  the 16 cited cells. Macros that need stage 2 or 3 stay TBD, and the json lists them by stage. No sentence of the text
  is edited here.
- Stage 2 ended (tsp job 215, 2026-11-27 12:12:54 JST, exit 0, 203 of 203 records). Stage 3 (job 216) stopped at
  its gate after 21 s. The two flagged records are G10 (seed-only control, double precision) at 24 × 24 without a mean
  flow at 1.99, BF16 and FP16, with all 8 replicas lost by 0.25 and 0.3 decay times. That is the registered divergence
  in its control form. The gate of §11.10 exempts that cell without naming a group, but `v21b_s3.gate` exempts it only
  in G1, so the stop comes from the implementation. Not requeued and not changed: this is the first author's decision.
  Before the stage-2 analysis was committed, only the counts of non-finite replicas of the six records at that cell
  (G1 and G10) were read. `scripts/v21b_s2_analysis.py` was tested on the stage-0 smoke records (4 replicas,
  0.05 decay times) and committed before any other stage-2 record was read.
- Stage 2 closed (2026-11-27): verdicts in `results/v21.md`. Phase 3, stage-2 part: `paper/scripts/v21_numbers.py`
  now generates the 54 stage-2 macros, with the estimators of their older generators, and `\vqStabN` (36, from G10).
  Only the 16 stage-3 macros stay TBD. `paper/scripts/v21_figures.py` draws Fig. 5 (`fig_v21_square`) from the v21b
  records. Cell-set choices are listed in the change list for the copy editor. No sentence of the text is edited here.
- False stop of stage 3 corrected, at the first author's ruling of 2026-11-27, relayed in Japanese, here translated: "fix it and queue it again".
  `v21b_s3.gate` now exempts 24 × 24 without a mean flow at ω = 1.99 in any group, as the gate of §11.10 step 2 reads
  (N_x = N_y = 24, so G4's 1 × 24 runs are not exempt). Nothing else changes: the driver and spec hashes of stages
  1–2, the stage-3 specs, the rate check and the stop rule (any non-finite replica in stage 3). The corrected gate
  passes on the stage-2 records: 203 of 203 records, none missing, no other non-finite replica. Stage 3 is requeued.
- Registered consequences overridden by the first author (2026-11-27), reason: text reports trends without fitted laws: A1 (clause dropped), C3 (abstract states FP16 up to 1.99), F1 (no ν law or exponent), A3 (N-dependence in words, both viscosities), A4 (value not quoted), the six-decay-time follow-up (paragraph dropped). AR2 is honored (`\vtRestC`). Details in `results/v21.md`.
- Stage 3 ended (tsp job 217, 2026-11-27 23:57:30 JST, exit 0): 240 of 240 records, none with a lost replica, no
  compile. `scripts/v21b_s3_analysis.py` was committed in 612dbbf before any stage-3 record was read.
  - The records were compacted to `results/v21b_s3.jsonl.gz` in the form of `v21b_s3.py compact` (the last record per
    key, sorted).
  - Two reporting fixes followed the first run; no estimator changed. A dictionary key collided and crashed the
    report. One cell kept fewer than two replicas for T6 and had no sd; it is now listed and left out of the summary.
  - One variant was added after the records were read and is marked as not registered: T6 on the modulus alone.
  - Verdicts are in `results/v21.md`.
  - Registered predictions that fail:
    - T6 in FP16;
    - `\vxAa`, on three FP16 slopes;
    - `\vyStoreAmp` (it grows with N);
    - `\vvTrtK` along the trajectory;
    - v16 W3 for the mixed arm.
  - T6 in BF16 fails, as predicted.
  - With the modulus alone, T6 passes in both formats (not registered). The registered estimator carries the
    uncorrected phase walk through cos θ.
- Phase 3, stage-3 part (2026-11-28). `paper/scripts/v21_numbers.py` now generates the stage-3 macros from
  `scripts/v21b_s3_analysis.py`, using the estimators of their older generators. That covers the 16 pending macros and
  23 cited ones that were not pending. The mixed arm of rule 1 replaces BGK in FP32.
  - Alternative values for the open text decisions are kept in the json only: T6 on the modulus, the store ratio cell
    by cell, and TRT κ from the start.
  - `paper/scripts/v21_figures.py` draws Fig. 1 (`fig_v21_step`) from G15 and Fig. 2 (`fig_v21_walk`) from G11, G13
    and G2.
  - `scripts/v21b_s3_analysis.py` gained two lookup helpers; its output is unchanged byte for byte.
  - No sentence of the text is edited here.
- Records for the text after Sec. IV was shortened (2026-12-07). `paper/scripts/v21_numbers.py` also writes
  `results/v21_text_verdicts.md`, the verdicts on the printed values of v15.1 A5 (field level and amplitude scatter at 1.95), v21 B3 (at
  1.98) and v17 N4, which only the text stated before. `paper/scripts/v21_text_left.py` writes
  `results/v21_text_left.md`: every macro that the base text v21.1.62 (3b88711) cites and a later text does not, with
  its value, generator block, sentence and record. No value changed.

## v22 (does the store floor break at 1.95 without a uniform flow?)

`notes/v22-prereg.md` with `scripts/v22_runs.py` and `scripts/v22_analysis.py`, on `claude/v22-floor-test`.

- Registration, driver and analysis: acd9e75 (pushed 2026-12-07 before 17:47:03 JST, when the draft PR was opened); 0522b3b changes only the usage line of the
  analysis (scipy is not in the project lock, so it runs with `uv run --no-project --with numpy --with scipy`). Both
  were pushed before any v22 run and before any v22 record existed.
- Code on the run host: the copy of `notes/v21b` above, with `scripts/v22_runs.py` (sha256 b9a4a75a…) and
  `scripts/v22_analysis.py` (4c808e91…) from 0522b3b, and `results/v21b_runs.jsonl.gz` (e8eb1204…, needed by the
  check) added. With the CR removed, every other file under `scripts/`, `src/`, `pyproject.toml` and `uv.lock` equals
  its blob in 0522b3b except `scripts/v13_counter_analysis.py`, which no v22 module imports.
- tsp job 221 (smoke) stopped at the check in 1 s: the copy lacked `results/v21b_runs.jsonl.gz`. Nothing ran.
- tsp job 222 (smoke) 17:49:41–17:55:36 JST, exit 0. 152 runs with 76 distinct starts, none shared with the 16
  v21b G1 runs at 1.95 at rest. The v21b G1 FP16 24 x 24 pair at 1.95 at rest was reproduced bit for bit through the
  v22 spec builder and runner. One 8-replica chunk (salt "v22smoke", not a v22 record): no non-finite replica, 2.0
  and 3.1 µs per node, step and replica (fully 16-bit, mixed), peak RSS 0.17 GiB. The analysis ran on it with every
  statistic finite (counts only were printed). No compile; numba index files unchanged.
- tsp job 223 (152 runs, 46.3 core-h at the registered rates) started 17:56:13 JST, 6 workers, longest first. It is
  not moved to the head of the queue.
- Job 223 ended 2026-12-08 00:45:27 JST, exit 0: 152 of 152 records, 40.9 core-h summed over the runs (0.88 of the
  registered estimate), no non-finite replica, peak PSS 0.40 GiB, no compile. The records were compacted on the PC
  by `v22_runs.py compact` to `results/v22_runs.jsonl.gz`. `scripts/v22_analysis.py` ran once, unchanged, and wrote
  `results/v22.md` and `results/v22.json`.
- Verdicts: **H-hold in FP16 and in BF16; H-bars does not hold**, f = 1.03 (95 % 0.92–1.17, 140 dof). The FP16
  slopes of y are +0.001 ± 0.066 (fully 16-bit) and −0.025 ± 0.055 (mixed); they exclude the v21b slopes at 5.8 and
  5.1 sigma_p. Every e_mode lies within 0.93–1.24 × floor. No deviation from the registration in the analysis.
- Not registered (exploratory, after the verdicts): v22 against v21b at the 12 shared cells, z = difference of y over
  the combined bootstrap s.e. Chi^2 = 29.4 on 12 (p = 0.003), of which 27.7 on the 8 FP16 cells, with the largest
  |z| = 2.8 (fully 16-bit N = 66, mixed N = 24). Within v22 the chunks of 8 show no excess scatter, so the v22
  verdicts stand on their own error bars. The excess between the two sets is not explained here. A run-level
  component shared by the replicas of one run would show up more in the 32-replica runs of v21b than in v22's
  8-replica chunks. f ≤ 1.17 in v22 allows f up to about 1.6 for 32-replica runs. But the FP16 excess needs f of
  about 2 on the v21b side (most of the combined variance is v21b's), so such a component could explain part of the
  excess at most, not all of it. Testing anything here would need its own registration.
- Follow-up, exploratory (2026-12-08, code reading and re-analysis only, no run).
  - **Replicas are independent by construction.**
    - The start is drawn by one PCG64 generator over all replicas.
    - The SR draws come from one splitmix64 state per run, used serially. No two of the 516 SR runs of v21b and v22
      have overlapping streams.
    - The correction acts per replica.
  - **No coupling seen in the records.** Increments show no coupling by replica index, and v22's chunks show no run-level
    component.
  - **The v21b row is the outlier.** At f = 1, v21b G1 FP16 without a flow disagrees with the floor (chi^2 29.3 on 8,
    p = 0.0003), with v15.1 (31.7 on 7) and with v22 (27.3 on 8). Every other set and pair agrees, within two mild
    BF16 values.
    - The v21b FP16 24 x 24 pair is reproduced bit for bit by the current code.
    - Counting the 6–16 comparable rows, it is a draw of about 1 in 50 to 1 in 300.
  - This supersedes the run-level speculation above.

## v22b (a run-level component in 32-replica runs?)

`notes/v22b-prereg.md` with `scripts/v22b_runs.py` and `scripts/v22b_analysis.py`: dcee576, pushed 2026-12-08
10:09 JST, before any v22b run. The first author approved the test without a separate approval of the estimate,
with the runs to end by the morning of 2026-12-09.

- Run host: the v22 copy above, with `scripts/v22b_runs.py` (sha256 1db3aa97…) and `scripts/v22b_analysis.py`
  (8d2dbd77…) from dcee576 added. The v22 scripts there are unchanged (they are identical in 0522b3b and dcee576).
- tsp job 224 (smoke), 10:09:42–10:15:17 JST, exit 0:
  - the v22 check passed again, including the v21b FP16 24 x 24 pair at 1.95 at rest bit for bit;
  - 352 v22b runs with 176 distinct starts, none shared with v21b or v22;
  - one FP16 24 x 24 pair of 32 replicas (salt "v22bsmoke", not a record): no non-finite replica, 1.7 µs per node,
    step and replica, peak RSS 0.17 GiB;
  - the analysis ran on it with every statistic finite (counts only); no compile.
- tsp job 225 (352 runs, 46.4 core-h at the registered rates), queued behind the smoke with a gate on its log. It
  started 10:15:17 JST with 6 workers, longest first, and is not moved to the head of the queue.
- Job 225 ended 2026-12-08 15:28:38 JST, exit 0: 352 of 352 runs, none stopped, 0 non-finite values among 3.79 M,
  31.2 core-h (the registered estimate was 46.4), peak PSS 0.34 GiB over 7 processes. Records:
  `results/v22b_runs.jsonl.gz`. The analysis ran once, unchanged from dcee576: `results/v22b.json`, `results/v22b.md`.
  - Q1: absent in FP16 (f = 1.05, 0.96–1.16) and in BF16 (0.97, 0.87–1.11).
  - Q2: on the floor in all six cells (e_mode 0.965–1.058 x floor).
  - Q3 (descriptive): v21b's D is 18.5, against a run median of 4.5 and a maximum of 16.9; none of the 48 D_k reaches
    it. The v21b FP16 mixed 24 x 24 value (0.804 x floor) lies below all 64 runs (0.844–1.303).
  - Reading, as fixed in §3 of the registration: the "bad draw" conditions hold and no contradicting outcome occurred.
  - No deviation from the registration.

## v22 pool: the omega = 1.95 no-flow numbers from every independent replica

`notes/v22pool-prereg.md`, committed before any pooled number that includes v22b was computed.
- This is a post-hoc departure from the consequence registered in `notes/v22-prereg.md` §6 (v21b stays the source
  under H-hold). The first author decided it after the v22 and v22b results, so as not to hide data. Nothing is
  dropped. `notes/v22b-prereg.md` §6 had left the choice to the first author.
- Already seen: the v21b + v22 pool (exploratory option (b) of the gap follow-up: ratio 1.08, BF16 1.15, FP16 1.04,
  range 0.84–1.65, `\vwSdTol` 0.85–1.23), and the v22b levels alone.
- Every replica counts once: v22 and v22b found no run-level component.
- The registered verdicts (v21b D1–D4, R1, R4; v22; v22b) stand as registered. Pooled values are descriptive next to
  them.
- Results: `scripts/v22_pool.py` -> `results/v22_pool.md`, `results/v22_pool.json`, `results/v22_pool_numbers.tex`
  (candidate macros, same names), `results/fig_v22_pool_square.pdf`.
  - The baseline check passed: on v21b alone, the unchanged generators reproduce all 161 macros of
    `paper/v21_numbers.tex`, the Fig. 4(a) values and the G1 verdicts of `results/v21b_s1.json`.
  - The first run stopped at the baseline check, before any pooled value was shown. Stage 1 ran after the text
    generator in one process, so it inherited the advanced bootstrap generator. Fixed by resetting the generator to
    its starting seed (16) before stage 1, as in a process of its own.
- Correction to the replica table of `notes/v22pool-prereg.md` §1: v21b has 16 replicas per arm at N = 66 and 8 at
  N = 96, not 32. The pooled counts there are FP16 80 and 40, and BF16 16 and 8 (v21b only). The weighting rule
  is unaffected. Macros found mechanically beyond the expected list: `\vpMixN` and `\vwCorrF`.
- Verdicts (registered from v21b, then the pool, descriptive):
  - D1 fail, then fail (2 of 12 out, then 1);
  - D2 pass, then pass;
  - D3 falls, then falls;
  - R1 pass, then pass (7 of 8, then 8 of 8);
  - R4 pass, then pass;
  - headline "FP16 mode at or below 1.05": false, then true;
  - headline "field in 1.2–1.45": false, then true;
  - headline "field N38": as before, then out of band.
- Consistency (descriptive): BF16 agrees across the sets. The FP16 heterogeneity sits in the v21b no-flow row alone,
  and v22 and v22b agree with each other.
- New, not cited: a resolved mean loss at rest in BF16 24 x 24, fully 16-bit, 0.037 ± 0.008 % (z = 4.9, from v22b).
- Installed as the paper's source (analysis only, no runs). `paper/scripts/v22_numbers.py` writes
  `paper/v22_numbers.tex` and `paper/data/v22_numbers.json`. `paper/scripts/v22_figures.py` writes
  `paper/fig_v22_square.pdf` (not in this public snapshot) and `paper/data/v22_figures.json`.
  - Each first checks that v21b alone reproduces the frozen v21 files, `paper/v21_numbers.tex` and the Fig. 4 values
    of `paper/data/v21_figures.json`; the v21 files are not changed.
  - Macro names are kept. 64 macros the text no longer cites go to the json only.
  - Two new macros give the pooled replica counts per arm: `\vkRepsFp`, `\vkRepsBf`.
  - The text reads the new files after two `paper/main.tex` (not in this public snapshot) lines change, left to the text branch:
    `\InputIfFileExists{v21_numbers}{}{}` becomes `\InputIfFileExists{v22_numbers}{}{}`, and
    `\includegraphics{fig_v21_square}` becomes `\includegraphics{fig_v22_square}`.
  - A build with these two changes differs from the current build only in the 17 numbers expected from
    `results/v22_pool.md`.

## v23 (omega = 1.9 on N x N lattices; not used in the paper)

Added to this index in the public snapshot, from the records themselves. `notes/v23-design.md` with
`scripts/v23_runs.py` and `scripts/v23_analysis.py`.

- Registered and approved by the first author on 2026-12-10 (minimal design at omega = 1.9, margin m = 1.15, no run
  at 1.8); the driver and the analysis were committed with the note before any v23 run (`notes/v23-design.md`,
  status line and §11).
- Records `results/v23_runs.jsonl.gz`; the registered analysis wrote `results/v23.md` and `results/v23.json`.
- Verdicts (`results/v23.md`): **outcome B, holds in the mode error only.** FP16 mode equivalent, 1.039 (95 %
  0.975–1.107); FP16 field departs, 1.471 (1.348–1.606); BF16 mode equivalent, 1.031 (0.956–1.112); BF16 field
  departs, 1.459 (1.342–1.586). Run-level check f = 1.10 (mode) and 1.11 (field), no inflation.
- Consequence (§12, 2026-12-11): the first author decided that the result does not enter the paper (the exit of §6);
  no paper file was changed. The records were kept on a branch that was not merged; this snapshot includes them.

## v24 (the fully 16-bit scheme against BGK in FP32 with the store of Lehmann et al.)

Added to this index in the public snapshot, from the records themselves. `notes/v24-design.md` with
`scripts/v24_runs.py` and `scripts/v24_analysis.py`.

- Registered and approved on 2026-12-11, with the decisions of §10 as recommended; no v24 run existed at
  registration. Revisions 2–4 of the design are dated 2026-12-11 and precede every production record (status
  line). The driver and the analysis were committed with the note before any production run.
- Runs (§9): production queued on 2026-12-11; the first job was stopped at the first author's request with no
  record written and requeued as one job per run; an interim look at 25 finished runs was taken at 19:10 JST, with no
  decision taken from it. All 114 runs ended with exit status 0 on 2026-12-11, with no non-finite replica and no
  saturated store. `compact` and the registered analysis ran unchanged on 2026-12-14.
- Verdicts (`results/v24.md`): **outcome O2**: M_a (FP16C, mode) smaller at all three omegas, F_a (FP16C, field)
  larger at 1.95 and 1.98, smaller at 1.99. Run-level check f = 1.02 (95 % 0.86–1.25) for both errors, no inflation.
- Post hoc, not registered (§11, 2026-12-14): the results are stated in three standard quantities (relative L2 error
  of the velocity, viscosity error, phase error), computed from the same records (`results/v24_posthoc.md`). The
  registered analysis and its verdicts are unchanged and remain the record.
- Departure from the registered consequence (§12, 2026-12-14): after seeing O2, the first author made the comparison
  with the baseline the main comparison of the paper, about ten sentences beyond what §6 allows for O2.
