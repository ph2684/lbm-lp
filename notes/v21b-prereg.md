# v21b registration: the projected collision throughout, on a clean design

Registered before any run of this design. It replaces the run plan of `notes/v21-prereg.md`. That file stays as it was
registered (dd2b453, amendment fb11974), and its cancelled preparation is logged in `notes/registrations.md`. Measures,
the rule against circular criteria and the divergence rule are those of `notes/v21-prereg.md` §2 and §7, unchanged.
The driver (`scripts/v21b_runs.py`) is written and checked after this design is approved and before any production
run. The analysis is committed before any record of this design is read.

## 1. Why

On 2026-11-25 the orchestrator session traced why the headline runs use the increment-form MRT collision (`irb`, and
its variant `imx`). It entered in v13 to test one point of a mock referee and could not be told apart from the
projected collision (`proj`) under SR. It then became the default by inheritance, and no record prefers it. The first
author chose to switch now rather than wait for block H. The paper will use one increment collision, the projected
collision of Eq. (proj), and the MRT form leaves the paper. Every number that rests on an `irb`/`imx` run is measured
again with `proj`, and its mixed-precision partner uses `proj` too. Since everything that rests on `irb` is rerun, the
patchwork of v13–v20 is replaced by one design with complete cells.

## 2. Inventory: cited records by collision

Ten macro files feed `paper/main.tex` (not in this public snapshot), and 273 of their macros are cited (v13 36, v14 17, v15.1 26, v15.2 12, v16 47,
v17 37, v18 10, v19 28, v20 60; v15 none). Records per block, from the committed files. "Cited" means that a macro
used in the text, or a figure, reads the block.

| record (block) | collision | lattices, ω, formats, schemes, rounding | cited for | status |
|---|---|---|---|---|
| v13 runs (M1–M4, kick variance and floors on 1 × N) | std, proj, irb, imx, with BGK and Λ = 1/4 rates | 1 × 8 – 1 × 927, ω 0.6–1.98, BF16/FP16/FP32, SR and RZ | write-back, κ growth (`\vxkgrow`), momentum per step (`\vxMI`, `\vxMM`, `\vxKM`) | proj and std exist: re-analysis on proj only. irb/imx leave the ranges "with the increment collisions" |
| v13c (A, C, E, E2, F, G, S) | std, proj | 1 × N, N_x × N_y, BF16, SR/RtN/RZ | RtN thresholds context, interventions on the walk (`\vxTbaseP`, `\vxTrem`, `\vxTimpP`, …) | stays (proj and BGK) |
| v13d (walk law, T) | std, proj, irb, std/l4 | 1 × 13 – 1 × 172, BF16/FP16, SR | walk law (`\vxTthree`, `\vxTreps`, `\vxTcorr`, Fig. 2) | proj and std exist: re-analysis without irb (the 5376 replicas become those of std and proj) |
| v13s (SQ) | std, proj, irb, std/l4 | 24, 38, 66, ω 1.95/1.98 | walk law on N × N (`\vxSqpass`, `\vxAa`) | proj exists: re-analysis without irb (count "9 of 10" recomputed over std and proj) |
| v11 K1 (RtN thresholds) | std, proj, moment-space | 1 × N, ω 1.2–1.9 | `\vxtS`, `\vxtP`, `\vxtM` | stays |
| v14 M, P, U, W, Q | std (BGK, store variants), TRT; few irb arms | N × N 24/38, 1 × N | `\vyRgrow`, `\vyRlaw`, `\vyPD`, `\vyStoreAmp`, `\vyRtnBgkA`, TRT macros | stays (BGK/TRT). The irb arms of P and U are not cited |
| v14 V (Va, Vb) | irb (and std) | 24, 38, ω 1.95/1.98, BF16/FP16, SR/RtN, 3 flows | `\vyKapR`, `\vyDR`, `\vyAccTh`, `\vyAccIn`, `\vyAccMed`, `\vtAccN` | rerun with proj (G6) |
| v15.1 runs, mass (A, B, C1–C4, D2) | irb; B also proj | A: 24–96 at 1.95, pairs; B: 24/38 at 1.98; C: RtN | pairs at 1.95 (`\vwNpair`, `\vvPoolM…`, `\vqFre…`), mode error vs N (`\vwPm…`, `\vwSdTol`, `\vwRc…`, `\vwNs…`), uncorrected R (`\vwRu…`), correction (`\vwCorrF`, `\vwMass…`, `\vwPcrossMom`, `\vyCorr`), C_f, RtN on N × N | rerun with proj (G1, G2, G5, G8) |
| v15.1 mech/mass (G, H, M) | irb | 24 × 24 at 1.98 across; H at 1.95–1.986 | operation groups (`\vtSc`, `\vtSn`), significand bits (`\vpEps…`), ν fit (`\vpNu…`) | rerun with proj (G1, G7; groups need a kernel change, §4) |
| v15.1 F, multi; D1 | irb | m wavelengths per box | not cited | dropped |
| v15.2 (R, S, Q, Z) | irb | RtN quantum correction; SR loss vs N along x; synthetic noise; sums | `\vqAlong…`, `\vvZm`, `\vqQR`, `\vqQK`, RtN with correction | rerun with proj (G1s, G5, G7, G8). The scrambled node order of R is not cited: dropped |
| v16 (L, M, R, W) | irb; W also std, proj, std/l4w | 1 × N | 1 × N sentences of Sec. III (`\vuL…`, `\vuR…`, Fig. 3, Fig. 4), single steps (`\vuW…`) | L, M, R rerun with proj (G3, G5). W: proj exists, re-analysis |
| v17 (N, L, G, U) | irb | N × N at 1.98/1.99; 1 × 24 at 512 replicas | 1.98–1.99 loss and ratios, groups, U = 0.02 | rerun with proj (G1, G4, G7) |
| v18 (TGV) | irb | 24, 38, 66 at 1.95, U = 0.02 | `\vs…`, `\vqTg…` | rerun with proj (G9) |
| v19 (seed-only controls) | irb (double precision) | 15 conditions | `\vqStabN` and the stability paragraph | rerun with proj (G10) |
| v20 (M, U, S) | irb | stress budget, U = 0.04, late seed-only energy | `\vpPL…`, `\vpCorr`, `\vpRU`, `\vpWaveLate`, … | rerun with proj (G7) |
| v21 first design | irb (H: std, proj) | – | – | cancelled before production (`notes/registrations.md`) |

In the Appendix ("Operation order"), the increment-form MRT and its Eq. (8) leave with the collision. That is a text
change for the copy-editor, listed in phase 3.

## 3. Clean design

Defaults, used wherever a test does not need otherwise: projected collision, SR, the correction of the total mass and
the total momentum every step (added by SR, totals in double precision), U = 0.08, flows at rest, across
(U_0y = 0.08) and along x (U_0x = 0.08), one decay time, ω ∈ {1.95, 1.98, 1.99}, both formats, both schemes as matched
pairs (same start; v21 §2). Replicas by lattice: 24 × 24 and 38 × 38: 32; 66 × 66: 16; 96 × 96: 8; 1 × N: 64. Salt
"v21b".

| group | stage | what | cells | departs from the defaults because |
|---|---|---|---|---|
| G1 | 1 | grid at ω = 1.95 | N = 24, 38, 66, 96 × rest, across, along × FP16, BF16 × pair (48 runs) | – |
| G1 | 2 | grid at ω = 1.98 | N = 24, 38, 66 × rest, across, along × formats × pair (36). 24 × 24 across: 64 replicas, the reference condition of G7 | N = 96 at 1.98 costs 8.7 h per run (104 core-h for the cell set) |
| G1 | 2 | grid at ω = 1.99 | across N = 24, 38, 66; at rest N = 24, 38, 66; along N = 24, 38 × formats × pair (32) | 24 × 24 at rest is run to record its divergence (stops early; ruling e). 66 × 66 along at 1.99 is left out: 7.9 h per run, and no sentence uses a flow along x at 1.99 beyond 24 × 24 |
| G1 | 2 | the ν fit | ω = 1.97 and 1.986, across, N = 24 (64 replicas) and 38 (32) × formats × pair (16) | two lattices carry the ν fit (five viscosities each) |
| G1s | 1 | SR mean loss against N, along x | BF16, ω = 1.95, N = 24, 38, 66, 96 with 64, 64, 32, 16 replicas × pair (8) | the loss along x needs more replicas (as v15.2 S) |
| G2 | 1 | without the correction / momentum only | fully 16-bit, ω = 1.95, N = 24, 38, 66, 96 × formats: uncorrected at rest; momentum only at rest and across (24) | the tests are about the correction itself |
| G3 | 1–2 | 1 × N | corrected pairs N = 16, 24, 48, 96, 192 at 1.95 and N = 16–96 at 1.98, both formats; uncorrected fully 16-bit N = 16–96 at 1.95 (100 marks); the mass lag (1 × 38, 1 × 96, U_0y = 0.08 and 0.02, momentum alone and both; FP16 1 × 96) (54) | as v16 L, M |
| G4 | 2 | the loss on 1 × 24 | BF16 pairs: 1.95 across (512 replicas), 1.98 rest, across, along (1536), 1.99 rest, across (3072) (12) | a mean of 0.1 % needs these replicas (as v17 L) |
| G5 | 1 | RtN | 1 × N at 1.95, N = 24, 48, 96, 192, proj and std, both formats, 16 starts, no correction (16; this is block H of v21 with its registered H1, H2 and the amendment); N × N at 1.95: 24 (32), 66 (8), at rest and across, without and with the RtN-added correction (12); with the RtN correction at 24, 38 × 1.95, 1.98 × 3 flows (24); quantum correction (24, 38 at 1.98 across and along; 24, 38, 66 at 1.95 across, with the SR-added variant at 24, 38) (14); the deterministic start on 1 × 24 against 24 × 24 (2) | RtN is deterministic, so starts are shifted (as v15.1 C) |
| G6 | 1 | κ and D on N × N, uncorrected | fully 16-bit, 24 and 38 × 1.95, 1.98 × 3 flows × formats (24) | as v14 Vb |
| G7 | 2 | the tests of the mean loss | at BF16 24 × 24, 1.98, across (64 replicas): U = 0.02 (128), U = 0.04 with U_0y 0.08 and 0.04, significand bits 7, 9, 10 (+7 mixed precision), moment-sum groups (9, needs the kernel change of §4), synthetic noise (4); the momentum budget (24 × 24 1.98, 38 × 38 1.99, 24 × 24 1.99 at U = 0.04 and 0.08; pairs; the last pair is the stress-budget check of the 24 × 24 point offered in v21 §6, run because it costs 0.6 core-h); late seed-only energy (2, double precision, 6 decay times) | each test varies one factor at the reference condition of v15.1 G and v20 M |
| G8 | 1 | the totals | FP32 sums node after node and pairwise, 38 × 38, 1.95, across, both formats (4); FP16 66 × 66 across with node-after-node sums (1, 8 replicas); flush to zero, FP16 38 × 38 (1) | as v15.1 D2, v15.2 Z |
| G9 | 1 | Taylor–Green vortex | 24, 38, 66 at 1.95, U = 0.02, both formats, pairs, 32 replicas (12) | U = 0.02: at 0.08 a perturbation of the size of the initial rounding grows in double precision |
| G10 | 2 | seed-only stability controls | every N × N condition at ω ≥ 1.98 that the text quotes (v19 style, double precision) (17) | – |

Total 387 runs. Not rerun and dropped: v15.1 D1 and F (wavelengths per box), the scrambled node order of v15.2 R, the
x-dependent perturbation of v15.1 C2, the `imx`/`irb` rows of v13, v13d and v13s, and the `irb` arms of v14 P and U.
None of them is cited. Optional cuts, each with the sentence that loses its support (§8):

- (c1) G1s at N = 96, −13.8 core-h: "the loss along x … over N in the range 24–96, growing as N^0.8" becomes 24–66.
- (c2) G2 at N = 96, −20.8 core-h: the uncorrected R ranges and the crosses of Fig. 5(a) end at N = 66.
- (c3) G1 at ω = 1.98 along x on 66 × 66, −15.5 core-h: the flow along x at 1.98 stays on 24 and 38.

## 4. Kernel check

What runs `proj` without a code change (`coll` = 2 is an argument of the cached N × N kernel `_sqc` through
`v15_2_kern`, and of the 1 × N column kernel):

- N × N SR, fully 16-bit, with the mass and momentum correction: run before (v13s, v15.1 B proj arms).
- RtN on 1 × N and N × N: run before (v13c E, E2).
- Significand bits (`pb`): the generic kernel with another format, any `coll`.
- RtN quantum correction, FP32 sums, flush to zero, synthetic noise, stress records, Taylor–Green vortex, seed-only
  controls, single steps: the runners take the spec as given. Only the spec builders hard-code `"irb"`
  (`v15_2_runs._add`, `v17_runs._add`, `v20_runs.spec`, `v18_tgv`, `v19_stab`, `v14_highomega` V). The new driver
  builds its specs with `coll` = "proj" and calls the existing runners. Those files are not edited.
- The mixed-precision arm (`arith` = "fp32") with `proj`: the same kernel, called with the FP32 format, plus the SR
  store. This path has not run with `proj` before.

Needs a code change, which requires approval before it is made: the moment-sum group kernel (`v15_1_mech._sqm`, and
`v17_runs._sqm17` with its split SUM bit) asserts `coll == 4` and implements only the increment-form MRT. A projected
version needs its own groups: the density and momentum sums of the equilibrium, the two projection sums Σ F^neq/36 and
Σ c F^neq/12, the equilibrium, the relaxation and the final addition. Its test: with every group on, it equals `_sqc`
with `coll` = 2 bit for bit over 40 steps (as the v17 self-test did for `irb`), and each group switched alone changes
the state. If it is not approved, the group test (G7, 9 runs) is dropped and the sentence on the density and momentum
sums against the nonconserved sums (`\vtSc`, `\vtSn`) loses its support.

Exactness checks before production (`scripts/v21b_runs.py verify`): committed `proj` records reproduced bit for bit
(v13s SQ BF16 24 × 24; v15.1 mass B proj, BF16 24 × 24 at 1.98 across; v13c E proj RtN 1 × 38; v16 W proj single step);
`tests/test_colx_exact.py` (proj on 1 × N against exact rational arithmetic); and for the new mixed-precision `proj`
arm, a 40-step check that its total mass and momentum after the correction equal the initial ones to the FP32 sums'
error and that it differs from the fully 16-bit arm. The 1 × N rate of `proj` has not been measured: stage 0 measures
it with one short job (1 × 96, 64 replicas, 0.1 decay time, proj and std) before stage 1 is queued.

## 5. Predictions and criteria

Rule for every cited number that rests on `irb`. The `irb` value now in the text is the prediction for `proj`. Two
cases:

- A quantity with a standard error: "as before" if |ln x_proj − ln x_irb| (or |x_proj − x_irb| for a signed
  quantity) ≤ 2 √(s_proj² + s_irb²).
- A count, a range, or a pass/fail of an earlier criterion: the earlier registered criterion is applied to `proj` with
  its registered band.

In band, the sentence keeps its wording and the macro is regenerated. Out of band, the sentence gives the `proj` value.
Where the qualitative claim changes (an interval that now contains 1, a sign, an exponent outside its registered band,
a stagnation that appears or disappears), the claim is narrowed or withdrawn, and the change is listed in phase 3.
Every reference is a measured value of another collision or an earlier registered band, never a fit that leaves the
judged point out.

Headline claims, with the prediction for `proj`:

| claim (irb value) | prediction for proj | note |
|---|---|---|
| pooled r_m at 1.95, N × N: 1.10 (RE 1.01–1.19); BF16 1.14, FP16 1.05 | as before in BF16; FP16 at or below 1.05 | FP16 66 × 66 phase of proj is 0.59 of irb's (v13s, 2.4σ) |
| pooled r_f 1.45 (1.38–1.52), falling with N (1.57 → 1.40) | below 1.45 (1.2–1.45), still falling | the odd nonequilibrium content of proj is about half of irb's (v13 ghost run, `notes/v13-mrt.md`), and the excess field error lives in the x-dependent modes |
| 1 × N: r_m 1.01 (`\vuLmix`), scatter 0.95–1.36 × Eq. (sd), rise 1.51–1.83 at 1.98 | as before | on 1 × N the store floor sets the residual for every increment collision (v16 W proj κ, D floors) |
| walk law, single steps, κ growth (v13 M, v16 W) | proj values exist; re-analysis only | v13 M1–M4 and v16 W proj already in the records |
| mean loss at 1.98, across, BF16 24 × 24: 1.03 ± 0.07 % | as before | v15.1 B5: proj/irb = 1.27 ± 0.19 (24 × 24) and 1.04 ± 0.13 (38 × 38) |
| ν exponent −1.99 ± 0.07 (five, 24 × 24), −1.77 ± 0.09 (four); 38 × 38 −1.83 ± 0.10 | as before; 38 × 38 now has five viscosities | – |
| r_m at 1.99 across 3.4–4.2 (24, 38) | as before | the loss share of e_m² is 0.88–0.94, and B5 says the loss is about the same |
| FP16 at 1.98: r_m 0.99–1.19, r_f 1.30–1.64 | r_m as before; r_f lower | as the pooled factors |
| the stress budget P/L 0.95–1.12 (16), 0.71 (mix) | as before; registered bands of v20 criterion M | the stress is measured in the same runs |
| RtN, increment collision at 1.95: biased, not stagnant, N^1.95 in BF16 | H2 and H1 of v21 as registered (amendment fb11974): stagnation of proj predicted at χ ≤ 0.02, though v13 E shows proj not stalled on 1 × 38 and 1 × 66 | if proj does not stagnate, the RtN paragraph's "biased" holds for the collision of the paper |
| TGV ratios 0.96–0.99 and 1.42–1.48, loss 0.06 ± 0.02 % | as the shear wave: r_f lower | v18 found the TGV "as on the shear wave" |
| stability: 15 quoted conditions stable; 24 × 24 at rest at 1.99 diverges | as before | the divergence is of the scheme in double precision (16 of 32 companions), which proj changes; recorded either way |

What is already seen for `proj` (disclosed): v13 M1–M4 (kick variance and floors on 1 × N), v13 S/v13s (walk on
N × N), v16 W (single SR steps), v15.1 B5 (the mean loss at 1.98, above), v13 counter E (RtN not stalled at 1.95 on
1 × 38, 1 × 66; BGK stalled), v11 K1 (RtN thresholds of proj), and the two differences above. The FP16 66 × 66 phase of
proj is 0.59 of irb's at about 2.4σ (θ_rms 0.0047 against 0.0080; v13s). The odd nonequilibrium content of proj is
about half of irb's, from the v13 ghost run as reported by the orchestrator's audit; I located the run but did not
re-derive the factor. They predict a lower FP16 mode error and a lower field error for proj, and no change in the
mean loss.

Block-specific criteria of `notes/v21-prereg.md` §5 (A–H, A-rest, C-rest) carry over to the same cells with `proj`,
with the same bands. Their "existing" references are replaced by the `proj` cells of this design. That gives, for
example, p₂₄ and p₃₈ from G1 rather than from irb records. Since those references are then new, A1 and F1 become
statements within one design, and the irb values serve only as predictions.

## 6. Rulings that carry over

- The 24 × 24, ω = 1.99, U = 0.08 cell is kept as one of the lattices (the first author's ruling of 2026-11-25,
  `notes/v21-prereg.md` §6). The stress-budget pair at that cell (G7) is reported. It does not decide the treatment.
- FP16 has the same cells as BF16.
- At-rest cells at ω = 1.99 are run where stable. 24 × 24 at rest is run only to record its divergence, and it gives no
  value in any range.

## 7. Run plan and cost

Rates: `proj` on N × N 3.1 µs per node, step and replica (slowest 3.7); 1 × N estimated 3.5 (slowest 4.5), measured in
stage 0; double precision 0.8 (1.0). Pessimistic = slowest × 2 (one redo).

| stage | groups | runs | nominal core-h | pessimistic core-h | wall, 6 workers (nominal–slowest) | wall, 4 workers |
|---|---|---|---|---|---|---|
| 0 | rate of proj on 1 × N, verify, smoke | – | < 1 | < 2 | < 1 h | < 1 h |
| 1 | G1 at 1.95, G1s, G2, G3 at 1.95, G5, G6, G8, G9 | 228 | 171.7 | 413.1 | 29–34 h | 43–52 h |
| 2 | G1 at 1.98, 1.99, 1.97, 1.986; G3 at 1.98; G4; G7; G10 | 159 | 180.1 | 432.1 | 30–36 h | 45–54 h |
| total | | 387 | 351.8 | 845.2 | 59–70 h | 88–106 h |

With the cuts c1–c3: −50.1 core-h nominal (301.7). The orchestrator's rough figure was 310 / 820. Longest single runs:
6.9 h (96 × 96 at 1.95, 16 replicas, along x) and 7.9 h (66 × 66 at 1.99, 16 replicas). Stage 1 suffices for
Sec. II–III and the ω = 1.95 part of Sec. IV, so their text can start while stage 2 runs. Each stage is one tsp job on
the private CPU socket, `nice -n 19`, 6 workers (4 if the load exceeds 14), runs longest first. It is not moved to the
head of the queue.

Memory. The runs stay far below 1 GiB (largest state about 15 MiB; parent and workers peaked at 0.28 GiB in the v21
smoke). The compile step is the risk. On 2026-11-25 it reached 9.06 GiB of resident memory in one process, twice the
4.4 GiB that was approved. A new copy of the code compiles again, because numba keys its cache to the source path and
time stamp. Two ways out, for the first author: (i) add only the new driver and notes to the existing run-host copy
of dd2b453. Its kernel sources are byte-identical to this commit, which is checked by hash and logged, so the cache is
reused and nothing compiles. (ii) approve one compile of about 9.1 GiB from a fresh copy.

## 8. Decisions for the first author

1. Approve the clean design and its cost (352 core-h nominal, 845 pessimistic, about 60–70 h wall over two stages),
   or the cuts c1–c3 (302 nominal).
2. The kernel change for the moment-sum groups with `proj` (§4), or drop the group test and its sentence.
3. Memory: reuse the compiled cache by adding the driver to the existing run-host copy (i), or a 9.1 GiB compile (ii).
4. Confirm the stages: stage 1 first, with the text of Sec. II–III started on its results.

## 9. Rulings of the first author and corrections before any run (2026-11-25)

Rulings, relayed by the orchestrator session before any run of this design:

1. Design: the full design, without the cuts c1–c3.
2. The moment-sum group test is dropped, and no projected version of `_sqm`/`_sqm17` is written. The sentence with
   `\vtSc` and `\vtSn` (the share of the loss from the density and momentum sums against the nonconserved sums) loses
   its support and is to be removed from the text. v21b therefore needs no code change in any existing file.
3. Memory: the runs use the existing run-host copy of dd2b453, with only the new driver added, so nothing compiles. The
   hashes of the kernel sources and of the driver on the run host, and their equality with the registration commit,
   are recorded in `notes/registrations.md`. The 9.06 GiB compile peak of job 208 stays recorded as an overrun of the
   approved 4.4 GiB.
4. Start: stage 0, then stage 1 at once. Stage 2 follows when stage 1 has finished, without a further approval, unless
   stage 0 or 1 shows a divergence (other than the registered one of 24 × 24 at rest at ω = 1.99), a failed verify, a
   rate above 1.5 times the estimate of §7, or a registered criterion that cannot be evaluated. In those cases the work
   stops and is reported.

Corrections from writing `scripts/v21b_runs.py`, before any run. Cells and criteria are unchanged unless stated.

- G6 mirrors block V of v14 with `proj`: its conditions (BF16 38 × 38 and FP16 38 × 38 at 1.95, BF16 24 × 24 at 1.98),
  its five flows (rest, U_0y = 0.02, 0.08, U_0x = 0.02, 0.08), the uncorrected arm at each (15), the momentum-corrected
  arm at rest, across and along (9), and the single-step kicks (3). Its salt is that of v14 V, so the kicks share the
  states of the BGK records they are compared with. That is 27 runs, where §3 had 24 on another set of conditions.
  `\vyAccTh`, `\vyKapR`, `\vyDR` and `\vyCorr` come from these same conditions.
- G5: the quantum correction runs in both formats (18 runs, where §3 had 14), and 24 × 24 with the RtN-added
  correction across at 1.95 appears once (it is a cell of both the v15.1 C3 and C4 sets). 70 runs.
- G7: 21 runs without the 9 group runs (U 3, significand bits 4, noise 4, budget pairs 8, late seed-only energy 2).
- G8: the node-after-node sums on FP16 66 × 66 get their own double-sum reference at 8 replicas with the same start
  (as v15.2 Z), so 7 runs.
- G4 counts its chunks of 512 replicas as runs (44).
- G10: the controls cover every G1 cell at ω ≥ 1.98 in both formats (38 runs, double precision), where §3 had 17.

Cost from the driver (`estimate`, rates of §7): stage 1 234 runs, 173.5 core-h; stage 2 203 runs, 183.1 core-h; total
437 runs, 356.7 core-h nominal. At the slowest rates with one redo, the pessimistic total is about 850 core-h. The wall
times of §7 hold to within 5 %.

## 10. Amendment (2026-11-25, after stage 0 stopped; before any production run): the check of the mixed proj arm

This amends §4 (exactness checks) and §9. The first bound of the check was wrong. §4 asked that the total mass and
momentum of the mixed-precision proj arm, after the correction, equal their initial values "to the FP32 sums' error",
and the driver used 1 ε. The correction is itself added by SR, so its rounding leaves a few ε in the totals every
step. Job 211 measured this on 8 seeds before this amendment was written (`results/v21b_diag_mix.txt`): mixed proj
2.2–4.6 ε, mixed irb 2.8–4.6 ε (the arm behind every published mixed-precision number), fully 16-bit 1.5–11 ε. The
corrected bound was set after that diagnostic was seen, and the first author approved it. It is a check of the code
path, not a criterion on any claim.

Corrected check (`check_mix`, 8 seeds, 40 steps, BF16 6 × 6, ω = 1.95, across, mass and momentum correction):

- the largest defect of the mixed proj arm is at most the largest of the mixed irb arm on the same seeds, and at
  most 12 ε;
- the mixed proj state is finite and differs from the fully 16-bit proj state;
- the switch of the collision is tested on the fully 16-bit arms: the proj and irb states differ.

Observation and what it predicts, registered before the production runs. On 7 of 8 seeds the mixed proj and the
mixed irb arms gave the same defects over 40 steps, so their states were very likely bit-identical. With one rate, both
collisions are BGK in exact arithmetic, and a difference at the level of the FP32 rounding rarely survives the BF16 SR
store with the same random bits. The mixed-precision proj partners of this design are therefore expected to be nearly
or exactly identical to the existing mixed irb records of the same start. Where the start differs (new salt), they
are expected to agree statistically. Any difference between the old ratios (irb) and the new ones (proj) is therefore
expected to come from the fully 16-bit arm.

## 11. Addendum, stage 3 (2026-11-26): every cited number from this design. Proposal (11.1–11.9); approved form (11.10)

The first author's ruling, relayed by the orchestrator: the older records are rerun in v21 as far as possible, because a
more complex paper is one of the threats to fear most. The aim is one design, one driver, one salt, one set of defaults,
and conditions that fit one small table. This section proposes the reruns and the drops. It was written without reading
any record of stage 1.

### 11.1 Defaults and two rules

The defaults of §3 hold: 1 × N with N ∈ {16, 24, 48, 96, 192} (192 at 1.95 only, as G3), N × N with N ∈ {24, 38, 66, 96}
(96 at 1.95 only, as G1), ω ∈ {1.95, 1.98, 1.99} as the values of §3, U = 0.08, flows at rest, across and along,
replicas by lattice (§3), salt "v21b", both formats. Two rules are added.

- Rule 1. The mixed-precision scheme is the mixed arm of this design everywhere: projected collision, FP32 arithmetic,
  SR store (or an RtN store where the test is RtN). The older controls used BGK in that arm. In exact arithmetic both
  are BGK, and §10 found them bit-identical on 7 of 8 seeds, so the BGK values are the predictions. BGK then appears
  only fully 16-bit, as the collision that writes back. Decision 2 below keeps BGK in the control of the single steps
  if the first author prefers the present wording there.
- Rule 2. The walk tests run without the correction and fully 16-bit, as before, because the correction removes the
  walk that they test.

### 11.2 Added groups

| group | what | cells | runs | replaces | macros and figures | departs from the defaults because |
|---|---|---|---|---|---|---|
| G11 | walk on 1 × N | std and proj, fully 16-bit, uncorrected, at rest, SR, both formats, 64 replicas; N = 16, 24, 48, 96, 192 at 1.95, 16–96 at 1.98 (the G3 set); θ predicted from D sampled before the runs and frozen | 36 | v13d T1, T3 | `\vxTthree`, `\vxTthrrng`, `\vxTthrom` (becomes 1.95–1.98), `\vxTstd`, `\vxTcorr`, `\vxTreps` (64 × 36), Fig. 2(a), the circles of Fig. 2(b) | uncorrected and at rest (rule 2). 1 × 192 at 1.98 is left out, as in G3 |
| G11t | the kick variance of BGK along the 16-bit run | std, the G11 cells (`v14_highomega.traj_one`, N_x = 1) | 18 | v14 R | `\vyRgrow`, `\vyRlaw`, now both on 1 × N, as their sentence says (v14 R took them from N × N) | – |
| G12 | interventions on the walk | BF16, 1 × 24, 48, 96 at 1.95 and 1.98, std and proj × remove, impose, linear; the baselines are the G11 runs of the same start | 36 | v13d T4 | `\vxTivom` (becomes 1.95–1.98), `\vxTbaseP`, `\vxTbaseS`, `\vxTrem`, `\vxTremS`, `\vxTimpP`, `\vxTimpS`, `\vxTlin` | BF16 only, as T4. The compensated store of T4 is not cited and is dropped |
| G13 | walk on N × N | std, fully 16-bit, uncorrected, at rest, N = 24–96 at 1.95 and 24–66 at 1.98; proj at the 1.98 cells (proj at 1.95 is the uncorrected arm of G2); both formats; θ predicted as in G11 | 20 | v13s, v13c A | `\vxSqpass`, `\vxSqN` (becomes 24–96; it also gives the range of the `\vyPD` sentence), `\vxSqom`, the stars of Fig. 2(b); `\vxAa` as slopes between 1 × N (G11) and N × N at the same N and ω (N = 24 and 96 at 1.95, 24 at 1.98: 12 slopes; v13c fitted N_x = 1, 4, 16, N) | – |
| G13k | single-step kicks along the companion | the 7 G13 cells × formats; std 16-bit, mixed, proj 16-bit; 8 states (`h.vc_one`) | 42 | v14 P, V c | `\vyPD`, `\vyKapB`, `\vyDB`, `\vyKapR`, `\vyDR` | 8 states, as v14 V c (a sampler, not a run) |
| G14 | attribution and RtN on N × N | (i) proj 16-bit and mixed, uncorrected, across and along, N = 24, 38 × 1.95, 1.98 × formats (32); (ii) mixed, uncorrected, at rest, the 7 G13 cells × formats (14); (iii) BGK fully 16-bit RtN, across and along, BF16, N = 24, 38 × 1.95, 1.98 (8); (iv) mixed with an RtN store, at rest, N = 24–96 at 1.95, 24 and 38 at 1.98 × formats (12) | 66 | v14 U, V a and b, M T | `\vyAccTh`, `\vyAccIn`, `\vyAccMed`, `\vtAccN` (30 conditions: uncorrected 16-bit of G2, G13, G14 over the mixed arm of G14); `\vyCorr` (momentum only over uncorrected, from G2 and G14 at rest and across, 12 conditions); `\vyRtnBgkA`; `\vyStoreAmp`, its FP16 value and `\vvStoreRat` (irb and the old TRT form leave the pool) | RtN arms start from shifted waves (`ysh`), as G5 |
| G15 | single SR steps | 1 × 96, U = 0.08, at rest, ω = 0.6, 1.0, 1.5, 1.7, 1.9, 1.95, 1.98, 1.99; std, TRT (`l4w`), proj, mixed; both formats (`v16_runs.w_one`) | 64 | v16 W; v11 K1c κ | `\vuW…`, Fig. 1 (now proj only); `\vxkgrow` as κ of std at 1.98 over that at 1.0 (K1c took κ from two χ lines); `\vxnurat`, `\vxomtop` | the ω sweep: the write-back grows as ω², and the control sentences cover ω ≤ 1.5. 1.99 is added |
| G15m | single steps at a small amplitude | U = 0.01, 1 × 96: proj and TRT at ω ≥ 1.9 (`w_one`); the moment-space collision, one step from the dithered start and κ (`v11_controls.XCol`, `_colx`) at the G15 ω | 3 jobs | v12 and v13 M1, v11 K1c (moment space), v14 W a | `\vxMI` (proj only: 0.35–0.38), `\vxMM`, `\vxKM`, `\vxUcoll`, `\vvTrtK` | U = 0.01: the TRT sentence is about values in one binade, and the moment-space rounding has weight 1 while the increment scales with U, so the comparison is specific to a small U |
| G16 | RtN thresholds | 1 × N, at rest, U = 0.01, ω = 1.2, 1.5, 1.9; std, proj, moment space; the χ scans of K1; 16 replicas (`_colx`) | 18 jobs | v11 K1 r | `\vxtS`, `\vxtSom`, `\vxtP`, `\vxtPom`, `\vxtPfloor`, `\vxtPomhi`, `\vxtM` | ω below the paper's: the threshold is crossed only there on 1 × N. U = 0.01, as K1: χ* depends on U, and the K1 values are the predictions |

Nothing else of v13 M2–M4, v13c (B–G, S), v14 M (except T), Q, W (except W a) and v12 is cited, so nothing else is
rerun. The G6 records of stage 1 (salt of v14 V) are superseded by G2, G13k and G14 and are cited by no macro.

### 11.3 Code and kernels

No kernel source and no existing file changes. Stage 3 adds spec builders and dispatch to `scripts/v21b_runs.py` after
stage 2 has started (its process has then loaded the driver), and the specs of stages 1 and 2 are checked to be
unchanged key by key. One compile is needed, which requires approval: `v13_drift_kernel._colz` (G11, G12) is not in the
run-host cache (12 cached kernels, among them `_sqc`, `_colx`, `_store_round`, `_mom_correct`). It is a 1 × N kernel of
the size of `_colx`. I propose one compile in a job of its own, under `ulimit -v 4 GiB`, with the peak recorded, before
the stage is queued. If the compile is not approved, G11 runs on the cached `_sqc` with N_x = 1 (`base.one`), X is
integrated from the mean flow recorded at 100 marks per decay time rather than every step (an estimator change of
`\vxTcorr`), and the interventions (G12) cannot run, so their sentences go (drop D6). Checked before the stage: that
`v13_square.predict_one` and `v13_drift.predict_one` resolve to cached kernels, by a smoke with the cache directory
read-only.

### 11.4 Predictions (the older value is the prediction; rule of §5)

| macro (older value) | prediction | note |
|---|---|---|
| `\vxTthree` 37 of 38 | at least 90 % of the points in the window 0.05 ≤ θ_pred ≤ 2 within a factor of 1.5 | proj 0.79–1.12, std 1.08–1.52 in v13d T3 |
| `\vxTcorr` 0.996 | ≥ 0.99 | proj 0.999, std 0.996 |
| `\vxTstd` 1.08–1.52 | within 1.0–1.6 | – |
| `\vyRgrow`, `\vyRlaw` | 1.46–2.09 and 0.83–1.24 | the 1 × N rows of v14 R |
| `\vxTbaseP` … `\vxTlin` | removal lowers θ at least tenfold; imposed over measured 0.9–1.35 (proj), 0.6–0.85 (std); linear 0.02–0.2 | v13d T4 |
| `\vxSqpass` 9 of 10 | the registered band of 1.5: proj passes in BF16; FP16 may fall low | proj 4 of 5, FP16 66 × 66 at 0.63 |
| `\vxAa` −0.53 to −0.44 | slopes in −0.6 to −0.4 | proj −0.53 to −0.47, std −0.50 to −0.44 |
| `\vyPD` 0.83–0.96 | as before | the mixed arm (rule 1) |
| `\vyKapB` 63–116, `\vyDB` 13–17 | as before | BGK only |
| `\vyKapR` 0.91–1.29, `\vyDR` 0.92–1.21 | as before | irb values (§5) |
| `\vyAccTh` 0.67–1.44, 13 of 15 within 0.7–1.4, median 1.04 | the same band; median within 0.9–1.15 | irb over the BGK mixed arm |
| `\vyCorr` 0.04–0.15 | as before | irb |
| `\vyRtnBgkA` 95–99 | as before | BGK only |
| `\vyStoreAmp` 1.4–2.3 | 1.6–1.9 (the BGK rows) | the old pool held irb and the old TRT form |
| `\vuWinc` 0.83–1.20, `\vuWin` 189 of 224 | proj 0.84–1.20, 92 of 112 within 0.9–1.1 | proj rows of v16 W |
| `\vuWslope`, `\vuWbgk…`, `\vuWtrt…`, `\vuWctl…` | as before; at 1.99 the BGK excess follows ω² | 1.99 is new |
| `\vxkgrow` 3.5–4.1 | as before | estimator now from G15 |
| `\vxMI`, `\vxMM`, `\vxKM`, `\vvTrtK` | 0.35–0.38, 1.82–2.05, 2.5–3.0, 0.66–0.79 | – |
| `\vxtS`, `\vxtP`, `\vxtPfloor`, `\vxtM` | 0.42–1.63, 0.15–0.20, below 0.11, 0.55–0.80 | v11 K1 |

### 11.5 Cost

Registered rates of §7; `v13_drift` at 5.5 µs per node, step and replica (its measured rate with proj), slowest 6.6.

| group | runs | nominal core-h | slowest core-h |
|---|---|---|---|
| G11 | 36 | 24.6 | 29.5 |
| G11t | 18 | 10.2 | 13.1 |
| G12 | 36 | 12.3 | 14.7 |
| G13 | 20 | 30.2 | 36.1 |
| G13k | 42 | 12.1 | 15.1 |
| G14 | 66 | 47.1 | 56.2 |
| G15, G15m | 67 | 0.7 | 0.8 |
| G16 | 18 | 2.8 | 3.6 |
| stage 3 | 303 | 139.8 | 169.1 (338 pessimistic) |

Wall at 6 workers 23–28 h, at 4 workers 34–41 h. Longest run 4.1–4.9 h (1 × 192 at 1.95). Stage 0 measured about half
the registered rates, so the nominal figures are likely high by about a factor of 2.

### 11.6 Proposed drops, for the first author (not decided here)

| drop | sentences that go | what is lost | saved |
|---|---|---|---|
| D1 the moment-space collision | l. 196 from "The moment-space collision passes the rounded density" to `\vxKM`; l. 259 "and the moment-space collision moves it to `\vxtM`"; "The figure omits the moment-space collision" (l. 196) and the last sentence of the Fig. 1 caption | the case that passing ρ and **j** through is not enough | the moment-space parts of G15m and G16; one collision fewer |
| D2 TRT | l. 192 "In TRT the momentum is carried by the odd part"; the TRT paragraph of l. 198 (`\vuWtrt…`, `\vvTrtK`); TRT in Fig. 1 | that a common two-rate collision writes back the mass only | the TRT arms of G15 and G15m |
| D3 the RtN thresholds at ω = 1.2–1.9 | l. 259 "On 1 × N nodes, BGK stops the wave below a threshold" and the next two sentences; `\vxtSom` in l. 93; "whereas with the projected collision it stagnates at ω = `\vxtPom`" (l. 303); l. 266 then rests "RtN stagnates with BGK" on the G5 BGK arms at 1.95 | the χ* values, their link to the stagnation condition of Croci and Giles, and the stagnation of proj at low ω | G16 |
| D4 the growth of the BGK kicks | l. 227 "because its kick variance grows" and "With that growth its phase is `\vyRlaw`" | why BGK sits above the law | G11t, 10 core-h |
| D5 RtN of the mixed store and of BGK on N × N | l. 295 "With a mean flow of `\vyFlowHi`, it removes", "The mixed-precision scheme with an RtN store shows the same bias" and "From BF16 to FP16, the bias falls" | that the RtN bias is of the store, not of the arithmetic | G14 (iii) and (iv): 20 runs |
| D6 the interventions | l. 225 from "The other three are interventions" to "a mean flow that walks" | three of the four tests that the walk is the phase error | G12, and the compile of §11.3 if G11 moves to `_sqc` |
| D7 the low-ω part of the single steps | l. 198 "From the equilibrium start at ω ≤ 1.5" and "Only `\vuWctlIn` values"; G15 keeps ω ≥ 1.9 plus 1.0 for `\vxkgrow` | the ω² slope and the start effect (also the audit item on `\vuWctlEarly`) | negligible cost; one range fewer |

### 11.7 Optional simplifications of the running design

- G6 (stage 1, 27 runs, 6.6 core-h, running): superseded by §11.2 and cited by nothing. Nothing is saved now. It can
  serve as a check that the kicks of the two salts agree.
- Stage 2: the flows along x at 1.99 (G1, 24 and 38) are checked in phase 3 against the sentences, and cells that no
  sentence cites are reported. The 64-replica cells of G1 and the replica counts of G4 and G7 are needed for the
  precision of the mean loss and stay.

### 11.8 Found while designing: older records cited but not in the list

- `sr_law` WP2, test T6 (`\vxTsix`, `\vxTsixn`, `\vxTsixgm`, `\vqTsixB`, `\vxUlawB`): Eq. (sr) for the decay rate at
  196 points with ω = 0.6–1.98, BGK. G11 can test it if `v13_drift` records the decay rate (to be checked), but only at
  1.95 and 1.98. There the older test already fails in BF16 (geometric mean 1.18–1.31), so the passing 93 % comes from
  lower ω. That is decision 4.
- v14 W a (TRT κ at U = 0.01, `\vvTrtK` through `v15_2_recheck`) and v12 momentum (`\vxMM`): moved to G15m.
- Mismatches of text and record: `\vyRgrow` reads N × N while its sentence is about 1 × N (fixed by G11t). K1 started
  RtN from dithered states, while l. 138 says shifted waves (G16 keeps the K1 start, so the sentence needs a qualifier;
  or G16 uses shifted starts and loses its predictions). `\vxSqpass` counts cell and collision pairs as "lattices".
  `\vyStoreAmp` pooled the old TRT form.

### 11.9 Decisions for the first author

1. Approve stage 3 (§11.2: 303 runs, 140 core-h nominal, 338 pessimistic, 23–28 h at 6 workers), queued after stage 2.
2. Rule 1: the mixed arm of this design as the only mixed-precision scheme, or keep BGK in the mixed control of G15.
3. The compile of `_colz` under a 4 GiB cap, or G11 on `_sqc` with the drop of the interventions (D6).
4. T6: re-evaluate on G11 at 1.95 and 1.98 (the sentence then reports the failure in BF16), add an ω sweep at 1.0, 1.5
   and 1.9 on 1 × 24, 48, 96 (about 1 core-h), or drop the two sentences of l. 182.
5. The drops D1–D7.

### 11.10 Approved form (registered 2026-11-26, before any record of stage 1 was read)

The first author's answer to decisions 1–5 of §11.9, relayed by the orchestrator in Japanese, here translated: "as
recommended". The recommendations were:

1. Stage 3 is approved and queued after stage 2, with the drops of item 5.
2. Rule 1 holds, in G15 too: the projected collision with FP32 arithmetic is the only mixed-precision scheme.
3. No compile of `_colz`. G11 runs on the cached `_sqc` with N_x = 1, and X is integrated from the mean flow at 100
   records per decay time (an estimator change of `\vxTcorr`, registered below).
4. T6: no added ω sweep. Eq. (sr) is evaluated again on G11 at 1.95 and 1.98. The sentence reports what is found,
   including a failure in BF16, and its wording is confirmed with the first author when the result is in.
5. Drops D1, D3, D4, D6 and D7. D2 (TRT, in G15 and G15m) and D5 (G14 iii and iv) stay.

What follows from them. G11t, G12, G16 and the moment-space parts of G15m go. Nothing of `v13_drift` is used:
G11 runs through `v16_runs.one`, and its kicks come from a new group G11k (`vc_one` with N_x = 1) instead of
`v13_drift.sample_d`, which needs `_colz`. G15 keeps ω ∈ {1.0, 1.9, 1.95, 1.98, 1.99}.

Code. A new driver `scripts/v21b_s3.py` imports `scripts/v21b_runs.py` and does not change it. This departs from
§11.3, which put the builders into `v21b_runs.py`. The stage-1 and stage-2 driver thus stays byte-identical, and at the
start of the job `check` compares its sha256 and that of the sorted keys of its specs with the values written into the
new driver. The run-host shell is also a new file, `v21b3.sh`. Job 213 is executing `v21b.sh`, and sh reads a script
while it runs it, so that file is not touched. No kernel source and no existing file changes.

| group | cells | runs | runner | macros and figures |
|---|---|---|---|---|
| G11 | std and proj, fully 16-bit, uncorrected, at rest, SR, 64 replicas, 100 records per decay time; 1 × N with N = 16, 24, 48, 96, 192 at 1.95 and 16–96 at 1.98; both formats. proj at 1.95 with N ≤ 96 is the walk arm of G3 (stage 1, the same run in another group) and is not repeated | 28 (+ 8 of G3) | `v16_runs.one` | `\vxTthree`, `\vxTthrrng`, `\vxTthrom` (becomes 1.95–1.98), `\vxTstd`, `\vxTcorr`, `\vxTreps` (64 × 36 = 2304), `\vxTsix`, `\vxTsixn`, `\vxTsixgm`, `\vqTsixB`; Fig. 2(a), the circles of Fig. 2(b) |
| G11k | the kicks of the G11 arms: 8 states of the double-precision trajectory, one SR step, 64 draws, at λt = 0, 0.2, 0.6, 1.0 | 36 | `v14_highomega.vc_one` | D and κ of the predictions of G11 |
| G13 | std at the 7 N × N cells, proj at the 3 cells at 1.98 (proj at 1.95 is G2); fully 16-bit, uncorrected, at rest; both formats | 20 | `v15_2_runs.one` | `\vxSqpass`, `\vxSqN` (becomes 24–96), `\vxSqom`, the stars of Fig. 2(b), `\vxAa` |
| G13k | the kicks at the 7 cells × formats: std fully 16-bit, the mixed arm, proj fully 16-bit | 42 | `vc_one` | `\vyPD`, `\vyKapB`, `\vyDB`, `\vyKapR`, `\vyDR`; D of the predictions of G13 and G2 |
| G14 | (i)–(iv) of §11.2 | 66 | `v15_2_runs.one` | `\vyAccTh`, `\vyAccIn`, `\vyAccMed`, `\vtAccN`, `\vyCorr`, `\vyRtnBgkA`, `\vyStoreAmp`, `\vvStoreRat` |
| G15 | 1 × 96, U = 0.08, ω ∈ {1.0, 1.9, 1.95, 1.98, 1.99}; std, TRT (`l4w`), proj, the mixed arm; both formats | 40 | `v16_runs.w_one` | `\vuWinc`, `\vuWin`, `\vuWbgk…`, `\vuWtrt…`, `\vuWctlLate`, `\vuWctlHi`, Fig. 1, `\vxkgrow`, `\vxnurat`, `\vxomtop` |
| G15m | TRT, 1 × 96, U = 0.01, ω ∈ {1.9, 1.95, 1.98, 1.99}; both formats | 8 | `w_one` | `\vvTrtK`, `\vxUcoll` |
| stage 3 | | 240 | | |

G15m departs from v14 W a (1 × 32) in its lattice, to keep the lattice of G15. κ is per N_x N_y, so the lattice is
not expected to matter.

Estimators. Nothing is fitted to the runs. The predictions are computed from the kick records by the formulas below.

- Predicted phase (G11, G13, G2). θ_pred² = (k ε / 36 N_x N_y)² Σ_{s ≤ T} D(s) (T − s + 1)², with T the steps of one
  decay time. D(s) is linear in λs between the snapshots of the arm's own kick run (G11k, G13k; the mean over the 8
  states). This is `v13_square.var_theta`; for N_x = 1 it is the formula of v13d. The measured θ_rms is the rms over
  the replicas of the unwrapped phase at one decay time.
- `\vxTcorr` (estimator change). X_r(t_m) is the trapezoid sum over the records of V = dJ_y ε / (36 N_x N_y). The
  value is the correlation of θ_r and k X_r at one decay time over the replicas of the G11 runs of one collision
  (18 runs × 64). `\vxTcorr` is the smaller of the two collisions. v13d summed V every step.
- T6 on G11. Per replica, β̂ = −T × the least-squares slope of ln[(1 + dA) cos θ] over the records with 0.2 ≤ t/T ≤ 1.
  That is the sin-projected amplitude relative to the companion; T = 1/λ of the record. The prediction is
  sd_pred² = T² Σ_s q(s) G(s)², with q(s) = κ(s) ε² / (N_x N_y), κ(s) linear between the G11k snapshots,
  G(s) = Σ_{t_m ≥ s} g_m and g the least-squares weights of the window. With a constant κ this is Eq. (sr). The ratio
  sd / sd_pred (ddof 1) is formed per cell. Its geometric mean and the fraction within 0.8–1.25 are reported per
  format and ω, for BGK (the collision of WP2) and for proj, apart. Replicas whose projected amplitude is not positive
  in the window are left out and counted.
- `\vxAa`. ln[θ_rms(N × N) / θ_rms(1 × N)] / ln N at N = 24 and 96 at 1.95, and at N = 24 at 1.98; std and proj, both
  formats (12 slopes).
- `\vxkgrow`. κ of std on the trajectory (row λt = 0.6 of `w_one`) at 1.98 over that at 1.0, per format; the same
  ratio for proj.
- `\vvTrtK`. κ / (2 − ω) of TRT at U = 0.01, rows λt = 0 and 0.6.
- Every other macro uses the estimator of its older analysis, applied to the new records, with the mixed arm of rule 1
  in place of the BGK one: `v13_square` (analyse) for `\vxSqpass`, `analyse_V` and the block-U analysis of
  `v14_highomega` for G13k and G14, and the block-W analysis of v16 for G15.

Predictions. They amend §11.4 where they differ.

- `\vxTthree`: at least 90 % of the points with 0.05 ≤ θ_pred ≤ 2 lie within a factor of 1.5. `\vxTstd`: 1.0–1.6.
  D4 drops the explanation of this excess, not the value.
- `\vxTcorr`: ≥ 0.99.
- T6, BF16 at both ω: geometric mean above 1.25, so the prediction fails. In WP2, BF16 at U = 0.08 (r = 20.48) gave
  ratios of 2.4–2.9 at ω ≥ 1.95. T6, FP16: geometric mean within 0.9–1.11, with at least 80 % within 0.8–1.25. WP2
  gave 1.02 and 1.07 at 1.95 and 1.98, but at r ≤ 20.48; G11 in FP16 has r = 164, outside WP2.
- `\vxSqpass`: at least 80 % of the 28 (cell, collision) pairs lie in the band 1/1.5–1.5, and every proj pair in BF16
  does.
- `\vxAa`: all 12 slopes lie in −0.6 to −0.4.
- G13k, G14, G15: as in §11.4.
- `\vxkgrow`: std 3–5 (K1c gave 3.5–4.1 with another estimator); proj 0.8–1.25.
- `\vvTrtK`: 0.66–0.79 at 1.9–1.98; at 1.99, κ / (2 − ω) within 0.6–0.9.

Dropped. The copy editor removes these sentences, and no macro listed here is generated.

- D1: `\vxMI`, `\vxMM`, `\vxKM`. Gone: "The figure omits the moment-space collision, which writes back at every ω",
  the sentences from "The moment-space collision passes" to `\vxKM` (l. 196), the last sentence of the Fig. 1
  caption, and "and the moment-space collision moves it to `\vxtM`" (l. 259).
- D3: `\vxtS`, `\vxtSom`, `\vxtP`, `\vxtPom`, `\vxtPfloor`, `\vxtPomhi`, `\vxtM`. Gone: l. 259 "On 1 × N nodes, BGK
  stops the wave below a threshold" and the next two sentences; `\vxtSom` in l. 93; "whereas with the projected
  collision it stagnates at ω = `\vxtPom`" (l. 303). l. 266 then rests "RtN stagnates with BGK" on the BGK arms of G5
  at 1.95.
- D4: `\vyRgrow`, `\vyRlaw`. Gone: l. 227 "because its kick variance grows …" and "With that growth its phase is
  `\vyRlaw` …".
- D6: `\vxTivom`, `\vxTbaseP`, `\vxTbaseS`, `\vxTrem`, `\vxTremS`, `\vxTimpP`, `\vxTimpS`, `\vxTlin`, `\vxUlawB`.
  Gone: l. 225 from "The other three are interventions" to "a mean flow that walks"; "Four tests" becomes one.
- D7: `\vuWctlEarly`, `\vuWctlIn`, `\vuWslope` (not generated; the orchestrator's answer of 2026-11-26). Gone: the
  sentence of the ω² growth of the BGK excess (l. 196), l. 198 "From the equilibrium start at ω ≤ 1.5" and "Only `\vuWctlIn`
  values". The points with ω < 1.9 other than 1.0 leave Fig. 1. The audit item on `\vuWctlEarly` (phase 3) goes with
  it.
- G6 of stage 1 is superseded and cited by no macro (§11.7).

Cost from the driver (`v21b_s3.py estimate`, the rates of §7): 240 runs, 113.2 core-h nominal, about 135 at the
slowest rates and 270 pessimistic (one redo). By group: G11 14.9, G11k 1.0, G13 30.2, G13k 19.5, G14 47.1, G15 0.4,
G15m 0.1. Wall time: 19–23 h at 6 workers, 28–34 h at 4. The longest run is 3.9 h (66 × 66 at 1.98). Stage 0
measured 0.61 of the registered rates.

The job: one tsp job on the private socket, behind stage 2, which runs only if stage 2 ended well. It runs
`v21b3.sh run`, `nice -n 19`, with 6 workers (4 if the load exceeds 14), longest first, not moved to the head of
the queue. Its steps:

1. `check`: the driver and spec hashes of stages 1–2, no key shared with them, and every G11 cell once between G11
   and G3.
2. `gate` on stage 2: all 203 records present, and no non-finite replica except at 24 × 24 at rest at 1.99. It
   reads the counts of non-finite replicas and nothing else.
3. `rate`: the mixed arm with the RtN store on 24 × 24 and BGK on 1 × 96. Stop if a rate exceeds 1.5 times its
   estimate.
4. The runs. Every record lists the numba signatures that its process compiled; none is expected.

The stop conditions are those of §9, ruling 4: a divergence (any non-finite replica in stage 3), a failed check, a
rate above 1.5 times the estimate, or a registered criterion that cannot be evaluated. In any of these, the work
stops and is reported.

The smoke before queueing:

- what runs: every walk and N × N run (114) and one single-step or kick run per kind of arm (20), at 4 replicas and
  1/20 decay time;
- how: under `ulimit -v` 4 GiB, with 2 workers;
- pass: every run is recorded, no replica is non-finite, no signature compiles in the parent or a worker, and the
  numba index files are unchanged (sha256 before and after).

The cache is not made read-only. If the in-tree cache directory is not writable, numba falls back to the user-wide
cache, which is empty, and compiles. The detection of any compile replaces it.
