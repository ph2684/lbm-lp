# v21 registration: runs that complete the design

Registered before any run of v21. Nothing below has been run. The driver (`scripts/v21_runs.py`) is committed and
checked before the production run. It only composes `_add` calls of the existing drivers, and no kernel changes. The
analysis (`scripts/v21_analysis.py`) is committed before any v21 record is read. Times and job numbers go into
`notes/registrations.md`.

## 1. Why

An external audit of 2026-11-25 regenerated all 626 macros of the manuscript byte for byte. It also found that the run
conditions, added block by block over v11–v20, cover the design unevenly. Coverage is nearly complete at ω = 1.95 and
thin at higher ω, in FP16 and in the flow arms. Several sentences therefore claim more than the records cover. The first
author decided on 2026-11-25 to add the runs that complete the design (option 3 of the audit). Each block below names
the sentence it tests, a prediction from the existing records and the laws of the paper, a criterion with its band, and
what each outcome does to the text. A criterion that fails is named where its result is used.

## 2. Common to all blocks

- Flow: shear wave u_x = U sin ky, k = 2π/N, U = 0.08, one decay time, steps = round(1/(ν k²)) with ν = (1/ω − 1/2)/3
  of the run value of ω. Run values: 1.95 = 1.9498533 (`v15_1_runs.OB`), 1.97 = 2 − 0.030 and 1.986 = 2 − 0.014 (as
  `v15_1_mech.DELTAS`), 1.98 = 1.9796908 (`OA`), 1.99 = 1.9900000. "Across" is U_0y = 0.08, "along" is U_0x = 0.08.
- Scheme: increment-form MRT with every rate ω (`irb`), SR, the correction of the total mass and the total momentum
  every step (`qcorr` = `qmass` = 1, `qround` = "sr", totals in double precision). A pair is the fully 16-bit run and
  the mixed-precision run (`arith` = "fp32", SR store) with identical keys otherwise. The seed of a run depends on the
  flow, format, lattice, ω, U, replica count and salt, not on `arith`, `coll` or `blk` (`v13_counter.Lat`), so the two
  runs of a pair start from the same rounded state. Exception: block H (RtN, no correction, BGK and projected collisions).
- Runner and records: N × N SR arms are arms of `scripts/v15_2_runs.py` as in v17 block N (records of
  `v15_1_runs.one`, 20 marks per decay time). 1 × N arms go through `scripts/v16_runs.py` as in v16 blocks L and R.
  Salt "v21" unless a run is the partner of an existing record, in which case it takes that record's salt and replica
  count (named in §4).
- Measures (as in v17 and v20): loss L = −100 ⟨Re[(ĉ − c_ref)/c_ref]⟩ after one decay time (%), s.e. over the replicas,
  z = L / s.e., resolved when z ≥ 3. Mode error e_m and field error e_f are as in `v15_1_analysis.Arm`, with bootstrap
  s.e. Ratios r_m = e_m(16)/e_m(mix) and r_f = e_f(16)/e_f(mix) are taken within a pair. The local exponent in ν
  between two viscosities on one lattice is p = ln(L₂/L₁)/ln(ν₂/ν₁), with s.e. from the two relative s.e. in quadrature.
  Pooling over records of one condition is the inverse-variance mean of `scripts/v20_inventory.py`.
- Fits in ν use `wfit` of `paper/scripts/v20_numbers.py` unchanged.
- Rule against circular criteria: a criterion compares a new value with one of two things. The first is a value or
  range from existing records of other lattices or conditions. The second is a fit over all points of a set that
  contains the judged value. No criterion compares a value with a fit from which that value was left out. Criterion U
  of v20 broke this rule (§6).
- A run with a non-finite replica, or a criterion that cannot be evaluated, stops the analysis of its block. It is
  reported, and no criterion is adapted.

## 3. What was seen before this registration

Every committed record in `notes/v20-loss-records.md` was seen, and every number quoted below from it. In particular,
the local exponents between ω = 1.98 and 1.99 with the flow across are p₂₄ = −2.32 ± 0.12 on 24 × 24 (1.029 ± 0.074
and 5.378 ± 0.239 %) and p₃₈ = −1.83 ± 0.10 on 38 × 38 (1.691 ± 0.112 and 6.256 ± 0.187 %). They differ by
3.2 combined s.e. The 38 × 38 local exponent between 1.95 and 1.98 is −2.9 (0.119 ± 0.045 %, not resolved). The
existing FP16 66 × 66 record at ω = 1.95 with the flow across (v15.2 Z, fully 16-bit only, 8 replicas, salt "v152")
reads −0.016 ± 0.017 %. Not seen: any record at a v21 condition other than those named in §4 as "existing". The RtN
records of v13 block E (BF16 1 × 38 and 1 × 66, BGK and projected) exist and were not read for this registration.

**Amendment (2026-11-25, after the registration was pushed in dd2b453 and before any H run or record).** A read-only
audit by the orchestrator session found that v13 block E bears on the prediction H2. I checked the record
(`notes/v13-drift-counter.md`, section E; BF16, U = 0.08, N_x = 1, 32 replicas, RtN, mean β_mod after one decay time).
The projected collision gives +0.067 on 1 × 66 (χ = 0.01, ω = 1.95), +0.027 on 1 × 38 (χ = 0.03, ω = 1.95) and −0.049
on 1 × 13 (χ = 0.1, ω = 1.98): it does not stall, and over-damps slightly at 1.95. BGK on the same cells gives −0.57,
−0.89 and −0.34: it stalls. This record is now known. H1 and H2, with their predictions and criteria, stand as
registered and are not tuned to it (§5 H).

## 4. Design and existing records

New runs (salt "v21" unless stated). Steps follow §2 and were checked against the records' convention: the 66 × 66,
38 × 38, 24 × 24 and 1 × N step counts of v15.1, v16 and v17 at the same ω are reproduced.

| block | format | lattice | ω | flow | runs | replicas | steps | note |
|---|---|---|---|---|---|---|---|---|
| A | BF16 | 66 × 66 | 1.99 | across | pair | 16 | 131,744 | |
| A | BF16 | 66 × 66 | 1.99 | rest | pair | 16 | 131,744 | added 2026-11-25 (§5, A-rest) |
| B | FP16 | 24 × 24 | 1.98 | rest | pair | 32 | 8,533 | |
| C | FP16 | 24 × 24 | 1.99 | across | pair | 32 | 17,421 | first FP16 at this ν |
| C | FP16 | 38 × 38 | 1.99 | across | pair | 32 | 43,673 | |
| C | FP16 | 66 × 66 | 1.99 | across | pair | 16 | 131,744 | |
| C | FP16 | 38 × 38 | 1.99 | rest | pair | 32 | 43,673 | added 2026-11-25 (§5, C-rest) |
| C | FP16 | 66 × 66 | 1.99 | rest | pair | 16 | 131,744 | added 2026-11-25 (§5, C-rest) |
| D | FP16 | 66 × 66 | 1.95 | across, along | pair each | 16 | 25,742 | |
| D | BF16, FP16 | 96 × 96 | 1.95 | rest | mixed precision only | 8 | 54,462 | salt "v16": partners of the fully 16-bit v15.1 (mass) A records |
| E | FP16 | 66 × 66 | 1.98 | rest, across | pair each | 16 | 64,533 | |
| F | BF16 | 38 × 38 | 1.97 | across | pair | 32 | 14,411 | |
| F | BF16 | 38 × 38 | 1.986 | across | pair | 32 | 31,132 | |
| F | BF16 | 24 × 24 | 1.97, 1.986 | across | mixed precision only | 64 | 5,749; 12,418 | salt "v16", keys of v15.1 (mass) H: partners of its fully 16-bit records |
| G | FP16 | 1 × 16, 24, 48, 96 | 1.98 | rest | pair each | 64 | 3,793; 8,533; 34,133; 136,533 | as v16 L |
| H | BF16, FP16 | 1 × 24, 48, 96, 192 | 1.95 | rest | BGK (`std`) and projected (`proj`), fully 16-bit, RtN | 16 starts | 3,404; 13,616; 54,462; 217,848 | as v16 R (start rounded by RtN, shifted replicas, no correction) |

Corrections to the run list I was given:

- Steps: all as given. Block F at 1.97 is 14,411 steps.
- D, 96 × 96: the fully 16-bit halves exist (v15.1 mass A, 8 replicas, salt "v16"). Only the mixed-precision partners
  are run, with the same salt, so the pair shares the start.
- F: mixed-precision partners of the fully 16-bit 24 × 24 records at 1.97 and 1.986 (v15.1 mass H, 64 replicas) are
  added, at 0.37 core-h. Without them, Fig. 5(b) has no mixed-precision point on 24 × 24 at these viscosities. They are
  struck if the first author declines (§9).
- H: the BGK half does not duplicate v16 R. v16 R ran the increment-form MRT (`irb`), and H runs the standard-form BGK
  and the projected collision. Nothing is dropped, and the `irb` reference at the same N and starts is v16 R (existing).
- A, 66 × 66 at rest, ω = 1.99: the first draft left it out because no sentence needed it. On 2026-11-25 the first
  author decided to add the runs at rest at ω = 1.99 that give FP16 the cells that BF16 has: the BF16 pair on 66 × 66,
  and FP16 pairs on 38 × 38 and 66 × 66 (A-rest and C-rest in §5).
- FP16 24 × 24 at rest at ω = 1.99 is not run. In BF16 every replica of that condition diverges within 0.2 decay
  times, and so do 16 of the 32 double-precision companions started from the BF16-rounded state. The condition is at
  the edge of the stability of the scheme itself (Uk/(2 − ω) = 2.09), so an FP16 run there would test that instability,
  not the rounding, and BF16 has no value in that cell to compare with.

Existing records used ("use existing"), with no new run:

| cell | record |
|---|---|
| BF16 66 × 66, 1.98, rest and across, pair | v17 N |
| FP16 66 × 66, 1.95, rest, pair | v15.1 mass A |
| BF16 and FP16 96 × 96, 1.95, rest, fully 16-bit | v15.1 mass A (partners in D) |
| BF16 24 × 24, 1.97 and 1.986, across, fully 16-bit | v15.1 mass H (partners in F) |
| BF16 1 × N, 1.98, corrected, pair | v16 L (reference of G for BF16) |
| FP16 1 × N, 1.95, corrected, pair | v16 L (reference of G3) |
| RtN, `irb`, 1 × N at 1.95, both formats | v16 R (reference of H) |
| BF16 1 × 38, 1 × 66, RtN, BGK and projected | v13 E (reported beside H, not pooled: different start) |
| FP16 66 × 66, 1.95, across, fully 16-bit | v15.2 Z, 8 replicas (reported beside D, not in the pair) |
| BGK under RtN on N × N at 1.95 | v14 T (unchanged; the sentence "BGK destroys the wave" is not retested) |

## 5. Blocks: claim, prediction, criterion, consequence

### A. BF16, 66 × 66, ω = 1.99, across

Claims tested: abstract and Sec. IV, r_m = 3.4–4.2 at ω = 1.99 with the flow across (`\vpRatCr`, 24 and 38 only), loss
5.4–6.3 % (`\vpLossCr`), mixed-precision share 0.14–0.15 (`\vpMixCr`), share of e_m² 0.88–0.94 (`\vpShareCr`),
"about ν⁻²", and the Discussion's extrapolation from the growth with N.

| # | prediction | criterion | consequence |
|---|---|---|---|
| A1 | the steepening between 1.98 and 1.99 is that of 38 × 38: p₆₆ = −1.83, L₆₆ = 1.865 × 3.70 = 6.9 % (5.9–7.9 for p in −1.63 to −2.03). Alternative: the 24 × 24 value −2.32 (L₆₆ = 8.6 %) | p₆₆ from v17 N at 1.98 (1.865 ± 0.171) and A. "As 38 × 38" if within 2 s.e. of p₃₈ and more than 2 s.e. from p₂₄; "as 24 × 24" the converse; otherwise "unresolved". Expected s.e. 0.14 | "as 38 × 38": one clause states that the steepening on 24 × 24 at 1.99 exceeds that of the two larger lattices. "As 24 × 24": the clause states that it does not. Either feeds §6 |
| A2 | r_m ≈ 4.3 (loss share scaled from 66 × 66 at 1.98, scatter as ν^(−1/2)) | r_m ∈ [3.0, 5.5] | in band: the range is regenerated over the lattices that §6 keeps. Below 3.0 or above 5.5: the 66 × 66 value is stated separately, with "the ratio falls / rises with N at ω = 1.99" |
| A3 | L grows with N at 1.99 (exponent about 0.3) | exponent of L over 24, 38, 66, and over 38, 66, both reported; "grows" if > 0 by 2 s.e. | the Discussion's "grows as N^0.47 at a fixed viscosity on three lattices" names both viscosities, or keeps 1.98 only if 1.99 does not grow |
| A4 | L_mix/L₁₆ ≈ 0.14 | ∈ [0.05, 0.30] | `\vpMixCr` regenerated; outside: stated |
| A5 | stable (Uk/(2 − ω) = 0.76) | no non-finite replica | otherwise stop and report |

### B. FP16, 24 × 24, ω = 1.98, at rest

Claims tested: Sec. IV says "in FP16 at ω = 1.98 … r_m 0.99–1.19, r_f 1.30–1.64. This holds on 24 × 24 and 38 × 38
nodes, at rest and with the flow across", but no 24 × 24 record exists at rest. The abstract says "tested up to
ω = 1.98 … stays at 0.99–1.19". The field error at rest is C_f ε ν^(−1/2) "within 1.08 at 1.98", which is BF16 only.

| # | prediction | criterion | consequence |
|---|---|---|---|
| B1 | r_m ≈ 1.05–1.15 | ∈ [0.85, 1.40] | pass: the sentence is true as written, and `\vtFpRm` is regenerated over the four conditions. Fail: the 24 × 24 value at rest is stated and the sentence is narrowed. Above 1.40, the abstract's "stays at" is replaced by the values |
| B2 | r_f ≈ 1.4 | ∈ [1.1, 1.9] | as B1 for `\vtFpRf` |
| B3 | e_f(16) = C_f ε ν^(−1/2), C_f = 0.43 as printed | ratio ∈ [0.8, 1.25] | pass: the tolerance at 1.98 covers both formats. Fail: the tolerance macro is regenerated, named as failed |
| B4 | L = 0.02 ± 0.013 % (as FP16 38 × 38 at rest) | not resolved | resolved: the FP16 loss sentence adds the rest state |

### C. FP16, ω = 1.99, across, 24, 38, 66 (first FP16 at this viscosity)

Claims tested: the abstract's "In FP16, tested up to ω = 1.98"; the Discussion's "They reach 1.98, and 1.99 in BF16";
the order of the loss in the unit roundoff, "close to second order" (one condition, formats of 7–10 bits); and the
caption of Fig. 5(b), "FP16 was not run at 1.99".

Prediction of the loss: L_FP16 = L_BF16 × 2^(−3q). With the BF16 values of the same lattice (24: 5.378 %, 38: 6.256 %,
66: block A), q = 2 gives 0.084, 0.098 and about 0.11 %. q = 1.74 gives 0.144 and 0.168 %, and q = 1 gives 0.67 and
0.78 %. The expected s.e. is about 0.02 %, so second order would be resolved at z ≈ 4–5.

| # | prediction | criterion | consequence |
|---|---|---|---|
| C1 | stable | no non-finite replica | otherwise stop and report |
| C2 | q = 2 | per lattice q_N = −log₂(L_FP16/L_BF16)/3, pooled over the lattices where L_FP16 is resolved. "First order excluded" if q − 1 > 3 s.e.; "consistent with second order" if \|q − 2\| ≤ 2 s.e.; "below second order" if q < 2 by more than 2 s.e. No lattice resolved: a one-sided bound | consistent and first order excluded: the order sentence adds the FP16/BF16 test at 1.99 on the resolved lattices. Below second order: "close to second order" is replaced by the measured orders. No lattice resolved: the bound is stated, and the sentence stays |
| C3 | r_m ≈ 1.2–1.5, because second-order loss reaches about half the scatter. I expect C3 to fail on at least one lattice | every r_m ∈ [0.85, 1.30] | pass: the abstract reads "tested up to ω = 1.99 with the flow across" and the range is regenerated. Fail: the abstract keeps "up to 1.98", and Sec. IV adds one sentence with the 1.99 values and the share of e_m² from the loss |
| C4 | – | FP16 points at 1.99 in Fig. 5(b) | in every outcome; the caption's "not run" goes |

### A-rest and C-rest. At rest at ω = 1.99: BF16 66 × 66; FP16 38 × 38 and 66 × 66 (added 2026-11-25)

These runs were added by the first author's decision of 2026-11-25, before any v21 run, so that FP16 at ω = 1.99 has
the cells that BF16 has. They are registered here before they are queued.

Claims tested: "At ω = 1.98 … at rest it stays at 0.36–0.43 % (exponent 0.16)", which is now a statement at 1.98
only. At ω = 1.99 the only value at rest is BF16 38 × 38 (L = 1.084 ± 0.132 %, r_m = 1.58). The abstract's FP16
sentence would cover 1.99 only with the flow across.

| # | prediction | criterion | consequence |
|---|---|---|---|
| AR1 | stable (Uk/(2 − ω) = 0.76) | no non-finite replica in either run of the pair | see the divergence rule below |
| AR2 | the loss at rest does not grow with N at 1.99, as at 1.98: L₆₆ ≈ 1.1 % (0.6–1.8), from 38 × 38 at 1.99, and from 66 × 66 at 1.98 (0.431 ± 0.138 %) with the 38 × 38 local exponent at rest between 1.98 and 1.99 | L₆₆/L₃₈ at rest at 1.99 ∈ [0.5, 2.0] | pass: the sentence "at rest it stays at …" covers 1.98 and 1.99, with the values regenerated. Fail: the 1.99 values are stated and the sentence keeps 1.98 |
| AR3 | r_m ≈ 1.6 | ∈ [1.2, 2.2] | the at-rest value is reported beside the 38 × 38 one; outside the band it is stated |
| AR4 | – | L_mix/L₁₆, if L₁₆ is resolved | enters `\vpMixMax`, `\vpMixMed`, `\vpMixN` |
| CR1 | stable (FP16 rounds 8 times more finely; BF16 at rest on 38 × 38 at 1.99 is stable) | no non-finite replica | see the divergence rule below |
| CR2 | r_m ≈ 1.05–1.25 (the loss at rest is too small to matter) | every r_m ∈ [0.85, 1.30] | with C3: if C3 and CR2 both pass, the abstract reads "tested up to ω = 1.99" without a qualifier. If only CR2 passes, one sentence says that at 1.99 the FP16 ratio stays at the CR2 values at rest and rises to the C3 values with the flow across. If CR2 fails, its values are stated |
| CR3 | L ≈ L_BF16/64 ≈ 0.017 % (38 × 38); 66 × 66 likewise | not resolved | resolved: q at rest is reported beside C2, and the FP16 loss sentence adds the rest state |

Divergence rule for A-rest and C-rest, and for any other v21 run (§7): the analysis of the block stops and the run is
reported, with the decay time at which each replica was lost and the number of double-precision companions lost (as
v17 did for 24 × 24 at rest). Nothing is rerun or changed without the first author. If the first author then lets the
text use the result, the stability paragraph of Sec. IV names the condition as diverging, as it does for 24 × 24 at
rest, and the cell gives no value in any range.

Stability controls: the v19 seed-only controls cover the 15 conditions now quoted at ω ≥ 1.98. The conditions of v21
at ω ≥ 1.98 have no such control. The text then says that the v19 controls cover the earlier conditions only, unless a
v19-style control block is registered and run (not part of this registration).

### D. ω = 1.95: FP16 66 × 66 with a flow; mixed precision on 96 × 96 at rest

Claims tested (abstract, Sec. IV): pooled r_m 1.10 over 16 pairs on N = 24, 38, 66 (random effects 1.01–1.19; BF16
1.14, FP16 1.05); r_f 1.45 (1.38–1.52), "a ratio that falls with N", 1.57 at N = 24 to 1.40 at N = 66. FP16 66 × 66 now
has a pair at rest only, and 96 × 96 has no pair. The flow along x gives a loss in BF16 that grows as N^0.8.

| # | prediction | criterion | consequence |
|---|---|---|---|
| D1 | each new r_m 1.0–1.15 | 66: ∈ [0.8, 1.4]; 96 (8 replicas): ∈ [0.7, 1.5] | a value outside its band is stated beside the pooled factor |
| D2 | pooled r_m over 20 pairs inside 1.01–1.19 | recomputed as in v15.1, fixed and random effects | macros regenerated. If the new random-effects interval contains 1, "larger than" becomes "within … of" |
| D3 | r_f(96) ≈ 1.34 (slope −0.11 in log N) | slope of log r_f against log N over 24, 38, 66, 96, pooled per N; "falls" if < 0 by ≥ 2 s.e. | fail: "a ratio that falls with N" is withdrawn from the abstract and Sec. IV, and the values are given. This criterion is new and stricter than the text's reading |
| D4 | FP16 66 × 66 loss along x and across ≈ 0.01 % | not resolved | resolved: stated in the FP16 loss sentence |

Fig. 5(a) gains the mixed-precision points at N = 96.

### E. FP16, 66 × 66, ω = 1.98, at rest and across

Claim tested: the FP16 sentence at 1.98, "on 24 × 24 and 38 × 38". BF16 has 66 × 66 at 1.98, and FP16 does not.

| # | prediction | criterion | consequence |
|---|---|---|---|
| E1 | r_m ≈ 1.0–1.15 at both | ∈ [0.85, 1.40] | pass: the sentence lists 24, 38, 66, and the ranges are regenerated. Fail: the 66 × 66 value is stated separately and the abstract's "stays" is narrowed to N ≤ 38 |
| E2 | r_f ≈ 1.3 | ∈ [1.0, 1.9] | as E1 |
| E3 | L ≈ 0.03 % across, 0.02 % at rest | not resolved | resolved: stated |

### F. BF16 38 × 38 across at ω = 1.97 and 1.986; mixed-precision partners on 24 × 24

Claims tested: "On 38 × 38 nodes, the exponent between 1.98 and 1.99 is −1.83 ± 0.10. The loss thus grows about as
ν⁻²." Also the Discussion's "about ν⁻² over a factor of 5.1 in ν" and the extrapolation built on it, the dashed
38 × 38 line of Fig. 5(b) (three viscosities), and "over the 16 conditions where the fully 16-bit loss is resolved,
the mixed-precision scheme loses at most 0.80 times as much (median 0.28)".

| # | prediction | criterion | consequence |
|---|---|---|---|
| F1 | L(1.97) ≈ 0.6–1.2 %, L(1.986) ≈ 3.0–4.0 %; five-point exponent on 38 × 38 between −1.8 and −2.3 (the 1.95 point lies below the 1.98–1.99 slope) | the fit over all five viscosities on 38 × 38, with χ². "About ν⁻² on 38 × 38" if the exponent ∈ [−2.4, −1.6] | pass: "about ν⁻²" cites the five-point fits of both lattices. Fail: "about ν⁻²" is replaced by the exponents with their χ², and the Discussion's extrapolation is restated with them. If χ² has p < 0.01, one clause says that one power law does not describe 38 × 38 over 1.95–1.99 |
| F1b | – | the four-point fit on 38 × 38 over 1.97–1.99, registered now and reported beside F1, not used as a criterion | – |
| F2 | L_mix/L₁₆ 0.1–0.4 at the four new conditions | reported | `\vpMixMax`, `\vpMixMed`, `\vpMixN` regenerated |
| F3 | r_m at 38 × 38 between its values at 1.98 and 1.99 | reported | Fig. 5(b) and the ranges regenerated |

### G. FP16, 1 × N, ω = 1.98, with the correction (as BF16 in v16 L)

Claims tested: Sec. III D says the scatter is 0.95–1.36 times Eq. (sd) "at all fourteen conditions (16 ≤ N ≤ 192,
both formats, ω = 1.95 and 1.98)", but 1.98 is BF16 only. "It rises by a factor of 1.51–1.83 (1.58 predicted)" is
BF16 only. So are "The arithmetic adds nothing measurable on 1 × N nodes" at 1.98 and "No loss is detected on 1 × 24
nodes".

| # | prediction | criterion | consequence |
|---|---|---|---|
| G1 | sd(a) = ε [κ_floor N/(4π²ν)]^½ (v16 L1) | ratio ∈ [0.7, 1.4] at ≥ 3 of 4 N | pass: "fourteen conditions" becomes eighteen, and `\vuLsd` is regenerated. Fail: the FP16 values at 1.98 are stated |
| G2 | r_m geometric mean ∈ [0.9, 1.25] (v16 L5) | as stated | pass: `\vuLmixr` over eighteen pairs. Fail: the 1.98 FP16 ratio is stated |
| G3 | sd(1.98)/sd(1.95), same N, FP16 = (ν₁.₉₅/ν₁.₉₈)^½ = 1.58 | within × 1.25 at ≥ 3 of 4 N | `\vuLnu` covers both formats, or the FP16 values are stated |
| G4 | no mean loss | \|z\| < 3 for all eight means | fail: "no loss is detected on 1 × N" is narrowed to BF16 |

### H. RtN at ω = 1.95 on 1 × N: BGK and the projected collision

Claims tested: Sec. III E says "the third condition is therefore SR, because RtN stagnates with BGK and the projected
collision and is biased with the increment collision". The Discussion says "with the projected collision it stagnates
at ω = 1.2". Stagnation of BGK is known from thresholds at ω = 1.2–1.9 (χ* = 0.42–1.63), and that of the projected
collision at 1.2 (0.15–0.20), with only a bound (below 0.11) at 1.5 and 1.9. At ω = 1.95, χ = νk²/ε is 0.075, 0.019,
0.0047, 0.0012 in BF16 and 0.60, 0.15, 0.038, 0.0094 in FP16 for N = 24, 48, 96, 192. This bears on referee B's
point M2 of v20, that the projected collision is an increment collision.

Stagnation measure (v16 R2): the decay rate over the second half of the run relative to the companion's. "Stagnates"
if < 0.5.

| # | prediction | criterion | consequence |
|---|---|---|---|
| H1 | BGK stagnates at all BF16 N and at FP16 N ≥ 48 (χ below χ*); FP16 N = 24 (χ = 0.60, inside the threshold range): no prediction | stagnates at each of the seven predicted conditions | pass: the sentence stands at 1.95. Fail: "stagnates with BGK" is narrowed to the ω of the thresholds, and the 1.95 outcome is stated |
| H2 | projected: stagnates where χ ≤ 0.02 (BF16 N ≥ 48, FP16 N = 192); weak prediction, since the threshold at 1.9 is only bounded | reported per condition; registered reading: "stagnates at 1.95" if at ≥ 1 condition | stagnates: the Discussion adds "and at 1.95", and the scope "increment-form MRT at ω = 1.95" stays. At no condition: Sec. III E says that both increment collisions are biased, not stagnant, at 1.95, the reason clause is narrowed (projected stagnation at 1.2 only), and the scope may widen to "increment collisions at 1.95" |
| H3 | – | amplitude bias where not stagnant, against `irb` (v16 R) | reported |

**Amendment (2026-11-25, before any H run or record; see §3).** v13 block E, now known, shows the projected collision
under RtN not stalled on BF16 1 × 38 and 1 × 66 at ω = 1.95. That runs against H2's prediction of stagnation at
χ ≤ 0.02. H2's prediction and criterion stand unchanged. To be judged in phase 3: the sentence "RtN stagnates with BGK
and the projected collision and is biased with the increment collision" rests on projected-collision thresholds
measured at ω = 1.2 (bounds only at 1.5 and 1.9). The contrast between the projected collision and the
increment-form MRT may therefore be a contrast in ω, and H decides it. The phase 3 report gives the projected collision
of H beside v16 R (`irb`) at the same N, with the same estimator.

## 6. The 24 × 24, ω = 1.99, U = 0.08 point

History. `notes/v20-prereg.md` §8 registered a consequence of criterion U. If R_U lay closer (in log) to the
four-viscosity trend, then "the 24 × 24, 0.010, U = 0.08 values leave the ranges (`\vtLossC`, `\vtMixFrac`,
`\vtShareC`, `\vtRatC`) and Fig. 5(b)". The result was R_U = 3.28 against 3.54 (trend) and 5.22 (measured ratio).
Commit 6f6acc9 (2026-11-21 00:28 JST) applied the consequence and left the point out. Commit 4edf3cd (2026-11-21 10:00
JST, v20.1) put it back in the fits, ranges and Fig. 5(b), and quotes both fits. The trigger was mock referee B (v20
report, M1). The referee argued, first, that the decision was made after the data were seen: both fits were in the
stage-0 inventory before criterion U was written. Second, the criterion is circular, since the trend it compares
against is the fit that excludes the point. Third, criterion U shows only that the loss at U = 0.04 steepens as the
trend does, not that the U = 0.08 value is contaminated. Fourth, the condition is stable with the flow across in
double precision (v19, v20 S). Fifth, the exclusion moves the exponent away from the ν⁻² of a simple argument. The
orchestrator session made the reversal a required change. The first author did not rule on it. `notes/registrations.md`
and `results/v20.md` state the registered consequence. The reversal is recorded in `notes/v20.1-referee-response.md` (not in this public snapshot)
and in the cover letter, and from v21 in the amendment in `notes/registrations.md`.

With the point: r_m at 1.99 across = 3.4–4.2, ν exponent on 24 × 24 = −1.99 ± 0.07 (χ² 15.6 on 3). Without it: 4.2
(38 × 38 only), −1.77 ± 0.09 (χ² 3.5 on 2).

**Ruling (2026-11-25).** Before any v21 run and before any v21 record was read, the first author ruled for option 1
below: the point is kept as one of the lattices at ω = 1.99, and both fits are quoted. This ruling sets aside the
consequence that `notes/v20-prereg.md` §8 registered for criterion U. The amendment of 2026-11-25 in
`notes/registrations.md` points here. Options 2 and 3 are kept below as the record of what was offered. The stress
budget pair of option 3 is not run.

Options offered to the first author, to be chosen before the records of block A are read:

| option | treatment | abstract ratio at 1.99 across | ν exponent |
|---|---|---|---|
| 1. Keep | the point is one of three lattices at 1.99 (24, 38, 66); both 24 × 24 fits quoted; the 38 × 38 five-point fit (F1) added | 3.4–max(4.2, r_m,66), predicted about 3.4–4.3 | −1.99 ± 0.07 (five points) beside −1.77 ± 0.09; 38 × 38 five-point fit; "about ν⁻²" if F1 passes |
| 2. Leave out, as registered in v20 | the v20 consequence is restored: out of the ranges and of Fig. 5(b) (or shown marked and excluded), and the reversal is recorded as withdrawn | min–max over 38 and 66, predicted about 4.2–4.3 (4.2 if A is not used) | −1.77 ± 0.09 on 24 × 24 (four points), with the 38 × 38 five-point fit (F1); `\vpNuFive` goes; `\vpMixN` 16 → 15 |
| 3. Decide by a new criterion that is not circular | the referee's own test: the momentum budget of v20 (criterion M, bands unchanged) run at this condition with `scripts/v20_runs.py` unchanged (24 × 24, 1.99, U = U_0y = 0.08, pair, 32 replicas; +0.45 core-h). "Consistent": the point measures the same mechanism and is kept (as option 1). "Partial" or "excluded": the point is left out (as option 2), with one sentence giving P/L there | as 1 or 2 by the outcome | as 1 or 2 by the outcome |

A second form of option 3 compares the lattices at the same two viscosities: p₂₄ against the inverse-variance mean of
p₃₈ and p₆₆, with the point left out if they differ by more than 3 s.e. and p₃₈ and p₆₆ agree within 2 s.e. It uses no
fit that excludes the point, but half of it has been seen (p₂₄ − p₃₈ = 3.2 s.e., §3), so I list it without
recommending it. Under option 3 the budget pair is added to the design and to §8 before any run.

## 7. Failures and divergence

A run with a non-finite replica stops the analysis of its block. It is reported, with no rerun and no change of design
without the first author's decision. A criterion that cannot be evaluated is reported as such. Every verdict, including
failures and wrong predictions, goes into `results/v21.md` and `notes/registrations.md`.

## 8. Run plan

Driver: `scripts/v21_runs.py`, committed with this registration. It composes `v15_1_runs._add` and `v15_2_runs.one`
and takes the partners of D and F from the committed records (`partners()`). It has `estimate`, `warm`, `verify`
(five committed records reproduced bit for bit: v16 R BF16 1 × 24, the v16 L FP16 1 × 16 pair at 1.95, the v15.1
mass A FP16 24 × 24 pair at rest), `smoke` (every arm, 4 replicas, 1/20 decay time) and `run` (longest first). The
kernels are those of v20: the cached `_sqc` through `v15_2_kern`, where `std`, `proj` and `irb` are the `coll` argument
of one kernel. No kernel is new.

Machine: the run host of v17–v20, CPU only, the private CPU tsp socket of the earlier blocks, `nice -n 19`, 6 workers
(4 if the load exceeds 14). The code is a copy of the registration commit. Jobs, in this order: (1) warm, verify and
smoke, short, which may go to the head of the queue; (2) one production job over all blocks, 6 workers, runs longest
first, which is not moved to the head of the queue.

Cost at 2.0 µs per node, step and replica (companion included; slowest measured 2.9 µs). Pessimistic = 2.9 µs × 2
(one redo). The warm-up, the loading of the cached kernels after the one compile, takes about 5 minutes per job.

| block | runs | nominal core-h | pessimistic core-h | longest run (h, 2.0–2.9 µs) |
|---|---|---|---|---|
| A (across and rest) | 4 | 20.4 | 59.2 | 5.1–7.4 |
| B | 2 | 0.2 | 0.5 | 0.1 |
| C (across 24, 38, 66; rest 38, 66) | 10 | 25.2 | 73.2 | 5.1–7.4 |
| D | 6 | 8.5 | 24.5 | 2.2–3.2 |
| E | 4 | 10.0 | 29.0 | 2.5–3.6 |
| F | 6 | 2.7 | 7.9 | 0.8–1.2 |
| G | 8 | 1.1 | 3.1 | 0.5–0.7 |
| H | 16 | 1.7 | 4.9 | 0.4–0.5 |
| total | 56 | 69.8 | 202.3 | |

(`scripts/v21_runs.py estimate` prints 87.2 core-h at the driver's nominal 2.5 µs, which is 69.75 at 2.0 µs.)

Order: the eight 5.1 h runs (66 × 66 at ω = 1.99: A across and at rest, C across and at rest), then E, D at 96 × 96,
C at 38 × 38, D at 66 × 66, F, G, H, B. Scheduled longest first, the wall time is 11.6 h with 6 workers at 2.0 µs and
16.9 h at 2.9 µs; 17.4 h and 25.3 h with 4 workers.

Memory. The state of the largest run is about 15 MiB (9 populations × 16 replicas × 66² × 8 bytes, with the
companion). The 1 GiB rule is at risk only from numba. With the cached kernels loaded in the parent before it forks,
the earlier jobs peaked at 0.28–0.52 GiB (proportional set size, parent and 6 workers; v15.2, v16, v20). The copy of
the code is new, so numba compiles the kernels once (its cache is keyed to the source path). The first author approved
on 2026-11-25 one compile step of about 4.4 GiB in a single process, from a copy of the registration commit. It runs
as `v21_runs.py warm` at the start of job (1), before any worker exists. Job (2) and the run part of job (1) only load
the cached kernels and stay within the usual limits. The PSS is sampled every 10 s (`*.mem.log`). A production job
above 1 GiB is stopped and reported.

## 9. Decisions of the first author (2026-11-25)

1. Design and cost: approved, to be queued at once.
2. and 6. At rest at ω = 1.99: added, giving BF16 66 × 66 and FP16 38 × 38 and 66 × 66 (A-rest, C-rest). FP16
   24 × 24 at rest is not run (§4).
3. The mixed-precision partners on 24 × 24 at 1.97 and 1.986 (F): kept.
4. The 24 × 24 point at ω = 1.99: option 1, kept (§6).
5. Memory: one compile step of about 4.4 GiB in one process, from a copy of the registration commit, approved.
   The runs themselves stay within the usual limits.

## 10. Times

Filled in `notes/registrations.md` when the registration is pushed and the jobs start.
