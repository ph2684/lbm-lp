# v24 design and registration: how close the fully 16-bit scheme comes to BGK in FP32 with the store of Lehmann et al. (FP16C and IEEE FP16), N x N (2026-12-11)

**Status: registered, approved 2026-12-11, with the decisions of §10 as recommended (BF16: §7). No v24 run existed
at registration.** **Revision 4 (2026-12-11, before any production record):** after the checks of §3.4 (results in
§1.4), FP16S is added as a third store (registered rule of check 4), every baseline cell runs as two independent runs,
and the run-level check of §5 is added (§8 says why). Revision 3: one baseline arm only, the prior store as published, uncorrected (the first author's
redirection; §8 records what was dropped). Revision 2 added the FP16C store. The driver `scripts/v24_runs.py` and the
analysis `scripts/v24_analysis.py` are committed with this note before any production run; the analysis runs
unchanged on the records. Nothing under `paper/` changes here.

**Frame.** The paper compares the fully 16-bit scheme with a mixed-precision control that already carries the
delta-form collision and the correction, so the ratio (1.05 at omega = 1.95; FP16 1.02, 0.99–1.04) measures only the
cost of 16-bit arithmetic, and the abstract ends with "not sufficient". The first author wants the paper's scheme,
16-bit arithmetic with its three ingredients, set against the 16-bit store of prior codes as published, and the
discussion to be how close it comes. The baseline is BGK in FP32 with the store of Lehmann et al., without a
correction, in FP16C (their best 16-bit floating-point format; it carries the outcome) and in IEEE FP16 (the format
of the fully 16-bit scheme; reported beside). The paper may grow by one Table I column, at most three Sec. IV
sentences and at most one abstract sentence, and by nothing under the exit of §6.

## 1. Prior data and the primary text (disclosed)

### 1.1 Records read before this design

Local reads of the committed records with the paper's `v15_1_analysis.Arm`:

- **G14 (iv)** (`results/v21b_s3.jsonl.gz`): FP32 arithmetic, RtN store, delta-form collision, uncorrected, at rest,
  dithered and shifted starts (`ysh = 1`), FP16 and BF16, N = 24, 38, 66, 96 at 1.95 and 24, 38 at 1.98. FP16 mode
  error RtN store / SR store (G14 (ii), unpaired starts): 0.55, 0.71, 0.60, 0.62 at 1.95 and 0.77, 0.60 at 1.98. FP16
  amplitude bias of the RtN store at most 0.20 % (96 x 96). FP16 field error of the RtN store 0.0023, 0.0036, 0.0052,
  0.0057 at N = 24–96 (1.95) and 0.0087, 0.0112 at N = 24, 38 (1.98), growing with N; the corrected fully 16-bit
  field error is about 0.0031 at 1.95 (flat in N) and 0.0058, 0.0053 at 1.98.
- **G14 (iii)**: fully 16-bit BGK with RtN arithmetic, BF16 with a flow: the wave is removed (94–99 %); not a baseline.
- **v14U** (`results/v14U_runs.jsonl.gz`, old runner `v14_highomega.m_one`, BGK, FP32 arithmetic, 38 x 38 FP16 at
  1.95, 32 replicas, shifted dithered starts for RtN). Mode / field error:

  | FP16 38 x 38, 1.95 | RtN store, uncorrected | SR store, uncorrected | corrected fully 16-bit (current, Table I arm) |
  |---|---|---|---|
  | rest | 0.0032 / 0.0036 | 0.0047 / 0.0051 | about 0.0005 / 0.0031 |
  | across 0.02 | 0.0102 / 0.0104 (mean phase −0.009) | 0.0073 / 0.0078 | – |
  | across 0.08 | 0.036 / 0.037 (mean phase −0.0325 rad) | 0.027 / 0.029 | 0.00065 / 0.0116 |

  So, cross-version and on one lattice, the current scheme against the uncorrected IEEE FP16 RtN store is about 0.15
  (mode) and 0.87 (field) at rest, 0.018 and 0.32 across. (v14U also holds a momentum-corrected RtN-store arm; it is
  not used here.)
- **v14M** block T: FP16 38 x 38, 1.95, rest, BGK RtN store without the shift (dithered starts only): mode 0.0026.
  **v14P**: FP16 RtN-store BGK at 66 x 66 (1.95) and 24 x 24 (1.998), rest; theta only (no field record).
- **BF16, old code (v14U)**: RtN store with the v14 correction loses 16–17 % of the amplitude with the flow across.
- Table I values and the abstract numbers (as printed at v22.1.18). Logged run times (`seconds`), for §4.
- No FP16C or FP16S record exists in this repository.

### 1.4 Checks run before production (revision 4; seen before any production record)

Run host, CPU, at e36e1fe, 38813f1 and 9eb462c (§3.4).
- Checks 1 and 2 bit-identical; check 3: 53 keys new and distinct. Check 5: bit for bit against a transcription read
  from the typeset listing (arXiv 2112.08926v2, the latest version, Appendix 8.8, Listing 1 lines 33–44, PDF p. 28);
  the comment of line 34 says round-to-nearest-even, the code rounds ties away from zero (1 + 2^-12 -> 0x7801).
  Smoke clean: no non-finite replica, no saturated code; 0 < |f − w| < 2^-14 for 0.44 % of stored values (0.1 % over
  a full decay time).
- **Check 4** (FP16S / FP16, 24 x 24, 1.95, across, 32 replicas, same start): registered pair, mode 1.55
  (1.20–1.99), field 1.46 (1.17–1.81). Two extra pairs with other salts (`v24side2`, `v24side3`), run outside the
  registration: 0.92 (0.65–1.30) / 0.92 (0.68–1.23) and 0.92 (0.67–1.27) / 0.94 (0.73–1.22). The three log ratios
  scatter with sd 0.30 against a bootstrap s.e. of about 0.13 per pair. The registered reading stands (FP16S added).
- **Check 6** (FP64 / FP32 arithmetic, FP16C store, 38 x 38, across, 32 replicas, same start): 0.91 (0.77–1.07) at
  1.95, 0.89 (0.80–0.99) at 1.98, mode and field alike. With the flow across the baseline's error is a mean phase
  bias (mean theta 0.020 against a replica sd of 0.007 at 1.95; 0.116 against 0.025 at 1.98), which FP64 arithmetic
  lowers by about 10 %. Descriptive; no design change; the name keeps "in FP32".
- Measured rate of the baseline runs: 1.03 µs per node-step-replica (FP32 arithmetic, store and companion included).
- Code changed after e36e1fe: 38813f1 adds FP32 twins of the check 6 runs (the registered comparator, production
  k = 0, did not exist before production; the twins share its start); 9eb462c matches the check 4 records by omega
  with a tolerance. Neither changes verdict, count or outcome code.

### 1.2 Lehmann et al., primary text (arXiv 2112.08926, full text read through a paper tool)

- **Formats (Sec. 3.1.2, Table 2, Fig. 2).** FP16C: 1 sign, 4 exponent, 11 mantissa bits, bias 15; no NaN or Inf;
  range ±1.999512; smallest normal 6.1 x 10^-5 (2^-14), smallest subnormal 3.0 x 10^-8 (2^-25); unit roundoff
  4.9 x 10^-4 (2^-11), half that of IEEE FP16. FP16S: IEEE FP16 with the range scaled by 2^-15 to ±2; same mantissa as
  FP16, smallest normal 1.9 x 10^-9.
- **What they say of the three.** FP16 "is inferior to both FP16S and FP16C" (Sec. 3.1.2); FP16S is to be preferred
  over FP16 for the DDFs (Sec. 3.1.2); in the Poiseuille test, for u_max at or above the tau = 1 value, FP16C is
  almost always better than FP16S, more so at higher Re (Sec. 4.1). The conclusions present FP16C as viable for
  FP32/16-bit mixed precision in many cases (Sec. 6).
- **Stored quantity (Sec. 2.2, eq. 3).** The shifted DDF f_i − w_i, unscaled; |f_i − w_i| up to 2 rho delta_shifted
  (D2Q9 delta_shifted = 0.31, Table 1), the reason ±2 suffices.
- **Conversion (Sec. 3.1.4, Listing 1 `float_to_half_custom`, `half_to_float_custom`).** FP32 → FP16C: add 0x800 to
  the FP32 bit pattern, then truncate 12 mantissa bits; normal for exponent above 112, a separate subnormal branch for
  101–112, zero below, saturation to 0x7FFF above the range. FP16C → FP32: branch-free decode with a leading-zero
  count via an int-to-float cast. FP16S: hardware `vstore_half_rte` of x 2^15 and `vload_half` x 2^-15 (Listing 1).
- **Store rounding, checked by transcription.** I transcribed both FP16C routines from the extracted text into numpy
  (scratch, not committed) and ran them over all 65536 codes: decode is monotone, round trip exact, max 1.9995117,
  smallest normal 2^-14, smallest subnormal 2^-25. **Ties round away from zero**, not to even, although the listing's
  comment says round-to-nearest-even (1 + 2^-12 → 0x3C01, odd); 2^-26 → 2^-25; 2^-27 → 0; inputs ≥ 2 saturate. The
  extraction may have dropped characters of the listing; the committed transcription is checked against the typeset
  PDF listing before use (§3.4, check 5).
- **Collision and order (Listing 2, D3Q19 SRT).** Equilibrium with three FMAs per population (footnote 1),
  rho − 1 added last, velocity from alternating ± sums divided by rho, velocity clamped, collision
  fma(1 − w, f, w f_eq), all in FP32. Only D3Q19 is listed; no D2Q9 code is given in the paper.
- **Tests and omega.** TGV at tau = 1 (omega = 1, Sec. 4.2; energy plateau near eps^2, cited at main.tex l. 268);
  Poiseuille at Re fixed with u_max and tau varied around tau = 1 (Sec. 4.1); from their stated parameters, the
  cavity (Re = 1000, L = 128, u_0 = 0.1) has nu = 0.0128, omega ≈ 1.86, and the Karman street (Re = 250, R = 32,
  u = 0.15) omega ≈ 1.63. None at omega ≥ 1.95.

### 1.3 Expectation before data (not a registered prediction)

The baseline is uncorrected, so its mode error carries the walk of the totals and, with a flow, the RtN phase drift;
the fully 16-bit scheme removes both with the correction. Its field error at rest is set by the store floor, which
FP16C halves against IEEE FP16 (unit roundoff 2^-11 against 2^-10). The RtN drift with a flow depends on the
increments relative to the ulp and may change by another factor. Scaled from §1.1 (cross-version; the field at rest from the delta-form RtN store of G14 (iv), which at 38 x 38 matches
BGK in v14U and v14M within 10 %; FP16C by halving):

| ratio fully 16-bit / baseline | IEEE FP16 store | FP16C store |
|---|---|---|
| mode, rest | about 0.15 (0.1–0.3 over N) | about 0.3 |
| mode, across 0.08 | about 0.02 | about 0.04 (drift factor unknown) |
| field, rest, 1.95 | 1.35, 0.86, 0.59, 0.54 at N = 24–96 | about 2.7, 1.7, 1.2, 1.1: **larger** |
| field, rest, 1.98 | 0.67, 0.47 at N = 24, 38 | about 1.3, 0.95 |
| field, across 0.08 | about 0.3 | about 0.6 |

So: M_a smaller in both stores at every omega; F_a against FP16C **larger** at rest at 1.95 (and so "larger" for the
omega by the per-condition clause), smaller with the flow across; against IEEE FP16, F_a larger at 24 x 24 at rest at
1.95 only. No prior datum exists for the baseline at 1.99 or for any FP16C store.

## 2. Question

On N x N nodes, at the FP16 conditions of Table I, after one decay time: how close do the wave-mode and velocity-field
errors of the fully 16-bit scheme (IEEE FP16; delta-form collision, correction, SR; the Table I arm) come to those of
BGK in FP32 with the store of Lehmann et al., uncorrected, in FP16C and in IEEE FP16?

## 3. The baseline arm

### 3.1 Arm (a)

BGK in FP32, uncorrected (`coll = "std"`, `rates = "bgk"`, `arith = "fp32"`, no `qcorr`/`qmass`). Each step: the
update in FP32 RtN (`_FMT["fp32"]`, no SR), then one rounding of every population by the store of §3.2. The arm with
the delta-form collision is not proposed: at rest it exists (G14 (iv)); with a flow, v14U BF16 shows the RtN-store
result unchanged between BGK and the delta-form collision (mean phase −3.34 and −3.32 rad).

### 3.2 The stores

| store | format | rounding | stored quantity (decision 2) | how it enters the runner |
|---|---|---|---|---|
| FP16C | 1 + 4 + 11, no Inf/NaN, saturating | their routine: add 0x800, truncate (ties away from zero) | f − w = F/36 | numba transcription of Listing 1 on fl32(F/36), decode, x 36 |
| IEEE FP16 | `_FMT["fp16"]` | ties to even (as `vstore_half_rte`) | f − w = F/36 | `_round(fl32(F/36), fp16, 0)`, then x 36 |
| FP16S (revision 4) | IEEE FP16 of x 2^15 (emin −29, max 2 − 2^-10) | ties to even | f − w = F/36 | `_round(fl32(F/36), FP16S, 0)`, then x 36 |

- **Runner.** A store hook in a subclass of `LatR`: the FP32 kernel unchanged, then in place of `h._store_round` a
  `_store(f, mode, cnt, st)` that maps each FP32 population F to fl32(F/36), encodes, decodes and multiplies by 36. The
  product is exact in FP32 (a 12-bit significand times 9 needs 16 bits, times 4 is exact), so the only extra rounding
  is fl32(F/36), relative 2^-24, below the store's 2^-12 or 2^-11 by a factor of 2^12 or more (a double rounding that
  can move a tie of the 16-bit store; reported, not corrected). New spec keys `store` ("fp16", "fp16c", "fp16s") and
  `chunk`; `prec` stays "fp16" for the record units (eps in dM, dJ).
- **Start.** The dithered start of l. 136 rounds the exact state by SR onto the grid of the arm's own store (the FP16C
  grid of F/36 for FP16C), plus the shift r/R if `ysh = 1` (decision 3).
- **Range (by hand from the equilibrium).** At U = 0.08 at rest or with the flow across,
  |F| ≤ max W_i |3 c·u + 4.5 (c·u)^2 − 1.5 u^2| ≈ 1.04 (axis populations at rest; 1.00 across; diagonals 0.58), so
  |f − w| ≤ 0.029; with the x 36 scaling |F| ≤ 1.04: both fit in ±2, and x 36 need not be dropped for range. With the
  flow along x (not in v24), |F| reaches about 2.2 and would saturate FP16C under x 36.
- **Why f − w (decision 2, recommended).** It is their stored quantity, so the arm then matches their store in
  format, rounding and quantity (§3.3). F = 36 (f − w) moves the subnormal and flush thresholds by a factor of 36 and
  the significand alignment by 9; the relative rounding is statistically the same. Keeping F leaves the store as in
  this paper (Sec. II A) and the name narrower.

**FP16S skipped (argument, plus one check); added in revision 4 because the registered check 4 excluded 1 (§1.4).** FP16S is IEEE FP16 rounding of x 2^15; for |f − w| ≥ 2^-14 both have the
same 11-bit significand and round identically (no overflow, since |f − w| ≤ 0.029). They differ only for
|f − w| < 2^-14 = 6.1 x 10^-5, where FP16 is subnormal with absolute spacing 2^-24 ≈ 6 x 10^-8, against an ulp of
about 8 x 10^-6 at |f − w| ≈ 0.01. Such values occur only near the zero crossings of the populations. Check 4
measures the difference on one cell.

### 3.3 FMA, operation order, and the name each variant supports

**Work to match their collision.** A D2Q9 transcription of Listing 2 (their order, three FMAs, rho − 1 last,
alternating velocity sums, velocity clamp, fma(1 − w, f, w f_eq)) as a new FP32 kernel; exact FMA emulation in numba
(the FP32 product is exact in FP64; the FP64 sum rounded to odd with a TwoSum sticky bit, then rounded to FP32); a
bit-level check against a hand reference. About 1–2 days. The D2Q9 version is an adaptation: the paper lists D3Q19.

**Why it is not proposed.** FP32 arithmetic rounds at 2^-24, the store at 2^-12 or 2^-11, and their own FP32/FP32
runs match FP64. Check 6 tests this here (`arith = "fp64"` against `"fp32"` on two cells). If equal within the
scatter, the order and FMA of the FP32 arithmetic cannot matter at this store.

| variant | name it supports in the text |
|---|---|
| FP16C by their routine, f − w stored | "BGK in FP32 with the FP16C store of Lehmann et al." (not "Lehmann's scheme", not "Lehmann's store scheme", which reads as their scheme) |
| IEEE FP16, ties to even, f − w stored | "BGK in FP32 with the FP16 store of Lehmann et al." |
| FP16C by their routine, F stored | "the FP16C format and conversion of Lehmann et al. applied to this paper's shifted populations" |
| IEEE FP16, F stored | "an RtN-store scheme" with the structure of the codes of Ref. [Lehmann2022] |
| any + their D2Q9-adapted collision with FMA and order | "a D2Q9 adaptation of the FP32/FP16C scheme of Lehmann et al."; never "the scheme of Lehmann et al." (D3Q19 listed; tests at omega ≤ 1.86) |

If check 6 passes, the sentence may add that the 32-bit arithmetic is not resolved against FP64 arithmetic at this
store. Every statement says the baseline has no correction.

### 3.4 Code path and checks

**Code path (verified by reading, not run).** `v21b_runs._add(..., coll="std", rnd="rne", arith="fp32", ysh=1)`
builds the spec; `v21b_runs.one` (`drv = "run"`) calls `v15_2_runs.one` → `v15_1_runs.one` with `Lat16 = LatR(LatQ)`;
without `qmass`, `LatQ.step` falls through to `v14_highomega.HWLat.step`: the FP32 kernel of the chosen collision
(`SqLat`) and `_store_round` with `sr = 0`. The f − w scaling and FP16C need the store hook of §3.2 (driver code only;
`src/lbmlp` unchanged). Never run before: any FP16C store. The v14 runner is still reachable through `drv = "v14m"`.

**RtN starts (decision 3).** On N x N nodes the runner starts every replica from an independent SR rounding of the
exact state (per node), plus a shift r/R along y when `ysh = 1`; the seed is crc32 of (flow, format, N, omega, U, U0,
R, salt) and contains neither `coll`, `arith` nor `rounding`. RtN replicas are therefore independent through the
dither; the limit of R shifted starts holds only for `start = "rtn"` (1 x N).

**Checks before the runs** (`v24_runs.py check`; a failure of 1, 2, 3 or 5 stops v24):
1. Bit for bit, current runner: the G14 (iv) FP16 24 x 24 cell at 1.95 at rest (proj, FP32, RtN store, `ysh = 1`, 32
   replicas) through `v21b_runs.one`; `t, theta, dA, dM, dJx, dJy, erel` identical (0.05 core-h).
2. Bit for bit, BGK RtN-store kernels: the v14U FP16 38 x 38 cell at 1.95 across 0.08, BGK, FP32, RtN, uncorrected,
   through `v21b_runs.one` with `drv = "v14m"` (0.3 core-h).
3. Keys distinct and absent from existing records.
4. FP16S = FP16 within scatter: arm (a), 24 x 24 at 1.95 across, 32 replicas, IEEE FP16 and FP16S stores (f − w),
   same starts; mode and field ratios with 95 % intervals, and the fraction of stored |f − w| < 2^-14 over the run
   (0.1 core-h). If an interval excludes 1, FP16S is added as a third store (decision).
5. **FP16C conversion, bit for bit.** The numba store against a direct transcription of Listing 1 in plain Python
   integers, written from the typeset PDF listing line by line (PDF page cited in the script): decode of all 65536
   codes; encode of (i) all decoded values, (ii) every midpoint between adjacent codes (ties) and its two FP32
   neighbors, (iii) the range ends (±1.9995117, the next FP32 values, ±2, large values), (iv) values below the
   smallest code (2^-25, 2^-26 and its FP32 neighbors, 2^-27, FP32 subnormals, ±0), (v) 10^7 random FP32 values in
   ±2.5 (against the same transcription vectorized in numpy). Plus a semantic test on (i)–(iv) and 10^5 of the
   random values: encode equals the exact nearest code with ties away from zero and saturation, computed with Python
   fractions.
6. Arithmetic order immaterial: FP16C store, `arith = "fp64"` against `"fp32"` at 38 x 38 across at 1.95 and 1.98,
   same starts; ratios with intervals (1.0 / 2.1 core-h). Descriptive; it picks the wording of §3.3, no verdict.
7. Smoke: one cell per store at 24 x 24, 0.05 decay time, counts only.

## 4. Design and cost

Arm (a), both stores, every FP16 condition of Table I; the fully 16-bit arm stays IEEE FP16 and is reused.

**Revision 4 (registered):** three stores (FP16C, FP16, FP16S), every cell in two runs of the registered size (salts
`v24k0`, `v24k1`): 114 runs. At the measured 1.03 µs (pessimistic 1.61 µs = measured x 4.06 / 2.6): 26.7 / 41.8
core-h per store, **80 / 125 core-h** in all (within the approved 158 pessimistic); longest run 2.6–4.1 h; wall at 8
workers 10–16 h (`v24_runs.py estimate`). The table below is the cost of revision 3, kept for the record.

| omega | N | flow | replicas (one run) | conditions | core-h per store, nominal / pessimistic |
|---|---|---|---|---|---|
| 1.95 | 24, 38, 66, 96 | rest, across 0.08 | 32, 32, 16, 8 | 8 | 9.1 / 14.1 |
| 1.98 | 24, 38, 66 | rest, across | 32 (64 at 24 across), 32, 16 | 6 | 8.3 / 12.9 |
| 1.99 | 24 (across only), 38, 66 | rest, across | 32, 32, 16 | 5 | 16.4 / 25.6 |
| FP16C | | | | 19 runs | 34 / 69 (x 1.3 for the conversion, pessimistic) |
| IEEE FP16 | | | | 19 runs | 34 / 53 |
| checks 1–7 | | | | | about 1.5 / 3 |
| **total** | | | | 38 runs + checks | **69 / 124**; wall at 6 workers about 12–21 h |
| registered (decision 8): FP16C rest cells doubled | | | | +9 runs | +17 / +34; wall 14–26 h |

Cost = N^2 R / (nu k^2) node-steps x rate (companion included, as logged). Nominal 2.6 µs (median of the logged v21b
G1 N x N runs, as v23); pessimistic 4.06 µs (the slowest logged G1 run), x 1.3 for the FP16C conversion, not yet
measured. The logged FP32 RtN-store runs (39) took 1.83–3.14 µs, median 2.0. Longest single run: 66 x 66 at 1.99, 16
replicas, 6.6–13.5 h; added replicas go into second runs of the registered size with their own salt, so the longest
run does not grow.

**Why these cells.** All FP16 conditions of Table I, so the new column has an entry in every row; 24 x 24 at 1.99 at
rest is dropped as in Table I (both schemes and the double-precision runs diverge there). The flow along x is left out
(not in Table I; it would saturate FP16C under x 36). IEEE FP16 is kept beside FP16C because the fully 16-bit scheme
is IEEE FP16: FP16C alone compares across formats (half the unit roundoff).

**Replicas and power.** The mode ratios are expected far from 1, so power does not limit them. The field ratio against
FP16C at rest is expected near 1–2.7 (§1.3), where the interval is the content of a "how close" statement. The
per-condition s.e. of ln e_field is about 0.06–0.08 at 32 replicas and about 0.15 at 8 (96 x 96), scaled from the
logged s.e. (0.02–0.03 at 256 replicas, v23 §9). Doubling the FP16C rest cells narrows these by 1/sqrt 2 for 17–34
core-h; recommended (decision 8), since these cells decide whether F_a is "larger" or "not resolved".

**Reused, not rerun** (the numerators are the Table I arms): the fully 16-bit FP16 arms of v21b G1 at every condition;
at 1.95 at rest the pooled set of the paper (v21b G1 + v22 + v22b, replica-equal weighting).

## 5. Quantities and decision rule (fixed before data)

**Quantities**, as Sec. IV and `paper/scripts/v21_numbers.py` `v15_2_A`: for each store S in {FP16C, FP16}, error E
in {mode, field}, omega w and condition c = (N, flow): e by `v15_1_analysis.Arm` (bootstrap s.e. over replicas);
x_c = ln(e_16 / e_S), s_c = hypot of the two s.e. (`A.ratio`). Per (S, E, w), the pooled ratio and its 95 % interval
[L, U] by `v15_2_analysis.re_pool` (random-effects centre, the estimator of `\vvPoolMrec`) over the conditions of w
(8, 6, 5). The bootstrap generator is seeded by crc32 of "v24|S|w|N|flow|arm". Where a cell has two runs (decision
8), the replicas are concatenated (replica-equal weighting, as `notes/v22pool-prereg.md`). Revision 4: S also in
{FP16S}, reported beside; every baseline cell has two runs.

**Run-level check (revision 4, v23 §5 in form).** Per error, over all baseline cells (three stores, 19 conditions):
x_k = ln(e_16 / e_S,k) for the two runs k of the cell against the common numerator, s_K their batch-means s.e. (sd
over the runs / sqrt 2), and f^2 = sum (K − 1) (s_K / s_S)^2 / sum (K − 1), with s_S the baseline's bootstrap s.e. of
the cell (the numerator is shared by the two runs, so its s.e. does not enter s_K); 95 % interval from chi^2 on
sum (K − 1) dof. If f > 1.25 and the lower end of the interval is above 1, the baseline's s.e. in every cell of that
error becomes f s_S, so s_c = hypot(s_16, f s_S), before the per-condition intervals and the pool. With K = 2 the check
has many cells but one dof each; f and its interval are reported in any case.

**Rule: interval-based, no margin.** For each (S, E, w):

| verdict | condition |
|---|---|
| **smaller** (fully 16-bit) | U < 1, and no condition has its own 95 % interval entirely above 1 |
| **larger** | L > 1, or some condition has its own 95 % interval entirely above 1 |
| **not resolved** | otherwise; carries no claim of equality |

The text states "how close" by the ratio and its interval, as the other Table I entries; the verdict decides only what
may be said. A margin is not used: it would add a notion the paper does not have. The per-condition clause keeps a
departure on one lattice from being averaged away. The FP16C verdicts carry the outcome (decision 4); the IEEE FP16
verdicts are reported beside them and open nothing by themselves.

**Count check (inside the analysis, before any verdict).** Every registered cell must be present with its registered
R (§4; for the reused arms, the counts the paper prints) and every run's last mark at one decay time (21 marks). A
cell that fails gets no ratio; any (S, E, w) with such a cell gets "incomplete" and no verdict. **Non-finite
replicas** are a result, not a missing count: a baseline cell with a non-finite replica whose double-precision
companion is finite is reported as "diverges (k of R)" and excluded from the pool; one such condition per w is allowed
with the count stated, more gives that w no verdict. Saturated codes (0x7FFF, 0xFFFF) are counted per run and
reported; they void no verdict.

## 6. Outcomes and what each allows in the paper (at most)

M_a and F_a are the FP16C verdicts of the mode and field ratios per omega. In every outcome that enters the paper,
both errors are stated together whenever either is, with ratio and interval, and the text says that the baseline has
no correction.

- **O1. M_a smaller at all three omegas, and F_a not larger at any.** At most: one abstract sentence of the shape "In
  FP16, its wave-mode error is x and its velocity-field error y times those of BGK in FP32 with the FP16C store of
  Lehmann et al., which has no correction"; Table I gains one column (FP16, ratio of mode errors to that baseline,
  entries as the other columns); Sec. IV at most three sentences: the definition of the baseline with its
  differences from their scheme, the field ratios, and the IEEE FP16 store.
- **O2. M_a smaller at all three omegas, F_a larger at some.** The same Table I column and at most three Sec. IV
  sentences; the abstract sentence of O1 is allowed only with y stated as found (larger) and is the first author's
  decision after the result; by default the abstract is unchanged.
- **O3. M_a smaller at some omegas only.** Table I column and the Sec. IV sentences, stating at which omegas; abstract
  unchanged.
- **O4. M_a smaller at no omega.** **Exit: nothing enters the paper.** The record stays in `results/v24.md`.

**Exit, in full: nothing enters the paper if** O4; or check 1, 2, 3 or 5 fails; or a w is incomplete for M_a (the
cells are reported, no outcome); or the first author decides after O1–O3 that the gain does not repay the text. The
paper is not changed to explain an O4.

**Expected (§1.3):** M_a smaller at all omegas; F_a larger at 1.95 (rest, small N), unknown at 1.98 and 1.99; so
**O2 is the likely outcome**. Whether an abstract sentence then states both ratios is left to the first author after
the result.

**Descriptive only (no verdict):** per-condition ratios; FP16C over IEEE FP16 for the baseline (the halving of
§1.3); the mean phase and amplitude bias of the baseline; the BGK / delta-form contrast at rest against G14 (iv);
checks 4 and 6; trends with N and omega.

## 7. BF16 (decision 6, deferred until after the result)

**Direction at approval (2026-12-11):** BF16 is expected to be set aside for this comparison, with the one Sec. IV
sentence below; no paper text is written before the result, and every BF16 row stays.

Proposal: compare with the store of Lehmann et al. in FP16 only, and say why in one sentence; BF16 stays in Table I
and every BF16 row of the mixed comparison stays (data are not hidden). Lehmann et al. do not test BF16.

Already in the body (v22.1.18):
- l. 263: on 1 x N the corrected BF16 mode error exceeds e_tr from N = `\vuLnsB` (14) (FP16 `\vuLnsH`, 33); "these
  lattices serve the mechanism"; the arithmetic adds nothing measurable there, the residual is set by the store.
- l. 270: RtN with BGK in BF16 stops or reverses the decay on 1 x N; RtN with the delta-form collision is biased,
  growing with N faster than the SR roundoff.
- l. 291: the RtN store is biased by `\vyStoreAmp` (0.8–9.1) % per decay time in BF16 at rest, `\vvStoreRat` (44)
  times less in FP16.
- Unprinted: on N x N the BF16 mode error exceeds e_tr from N about `\vwNsB` = 27 (FP16 `\vwNsH` = 94).
- Not in the body: v14U, BF16 RtN store with the (momentum) correction loses 16–17 % with the flow across.

One sentence would be needed in Sec. IV, shape: "In BF16 the corrected mode error exceeds the truncation error from
N ≈ 27 and an RtN store is biased by up to 9 % per decay time, so the comparison with the store of Lehmann et al. is
made in FP16." It would print `\vwNsB`. Whether the abstract's last sentence (BF16 up to 6.7 at 1.99) changes is a
separate call; v24 does not require it.

## 8. Threats

- **Amendment before production (revision 4).** The registered check 4 excluded 1 for FP16S / FP16, and two extra
  pairs did not; the three log ratios scatter about twice as much as the bootstrap s.e. says. So the per-replica s.e.
  may understate run-to-run scatter for this baseline, whose registered cells were single runs. Every cell now has two
  runs and the run-level check of §5 guards the intervals; FP16S is added by the registered rule. Made before any
  production record existed; the numerator arms and the rule are unchanged.
- **Declined arm.** The baseline with the paper's correction added was dropped by the first author: beating the store
  of prior codes with a mixed-precision scheme that carries the correction would turn the paper into a proposal of
  that correction, while the question is how close 16-bit arithmetic with the correction comes to the published
  store. The paper's mixed-precision control (FP32 arithmetic, SR store, with the correction) already shows what the
  correction does with wider arithmetic.
- **The comparison includes the correction.** The baseline has no correction and the fully 16-bit scheme has one, so
  the mode ratio mostly measures what the correction removes (the walk and, with a flow, the RtN drift). The text says
  that the baseline has no correction (§6) and states the field ratio with the mode ratio.
- **Not their scheme.** Collision (D3Q19 listed, D2Q9 not), FMA, operation order and test regime (omega ≤ 1.86)
  differ (§1.2, §3.3). Only the store matches; any text names the store, never their scheme.
- **Across formats.** The fully 16-bit scheme is IEEE FP16 and the FP16C baseline has half its unit roundoff; hence
  the IEEE FP16 store beside it.
- **Their routine rounds ties away from zero** though its comment says to even. The arm uses the routine as published
  (it is their store); exact ties of FP32 inputs occur at a frequency of about 2^-12 and their bias is not expected to
  be resolved. The extraction may differ from the typeset listing; check 5 transcribes from the PDF.
- **Scaling.** f − w (recommended) or F changes the subnormal threshold by 36; range fits either way at rest and
  across, not along x.
- **Cross-version expectation.** §1.3 uses the v14 runner (IEEE FP16) and halves it for FP16C; check 2 ties the
  kernels only.
- **Complexity.** A second reference beside the mixed control, in two stores. The cap is §6 (one column, three
  sentences, one abstract sentence); replacing the mixed control is not proposed (it attributes errors to the store,
  l. 53).
- **Prior data seen.** The rule has no tuned constant; the choice of FP16C as the verdict store was made knowing
  §1.3 and goes against the scheme in the field error.
- **Selective reporting.** O4 drops a result unfavorable to the scheme; the paper then makes no claim about prior
  codes, and the record stays in the repository.
- **Multiplicity.** 2 stores x 2 errors x 3 omegas at 95 %; any abstract sentence needs M_a in FP16C at all three
  omegas.
- **Starts.** With `ysh = 1`, starts differ from the Table I arms; the estimator is unpaired either way.

## 9. Runs

On the usual run host, CPU only, never GPUs: the CPU task-spooler socket, `nice -n 19`, at most 6 workers (4 if the
load is above 14; revision 4: up to 8 allowed by the first author when the host is free, the count used and the load
recorded here), longest first, one job, not moved to the head of the queue (it exceeds an hour). First `check`,
then the smoke; a failure of either stops v24 before production. Records `results/v24_runs.jsonl.gz`; analysis
`results/v24.md`, `results/v24.json`. Nothing is written to `paper/`.

**Run log.** Production queued 2026-12-11 12:05 JST at fea67d3 as one job, `run --jobs 8`: the host had 20 cores and a
load average of 2.2–3.0 before queuing, so 8 workers were used (expected 10–16 h at the measured rate).
At 13:59 JST that job was stopped at the first author's request, with no record written (the longest runs come
first), so that the number of workers can be changed while the runs proceed. The driver gained `list` and
`one --only <i>`: each registered run is one queued job, one process on one core, writing its own file
`v24_runs/<i>.jsonl`. The number of runs at once is the slot count of the queue. `compact` reads those files and still
refuses unless the keys equal the 114 registered specs. What a run computes, its seed and its salt are unchanged:
the smoke keys of FP16C and FP16 run through `one` gave records identical, field by field, to those of the pool
(`seconds` aside). Requeued at 16 runs at once, longest first.
At 19:10 JST an interim look at the partial records (25 finished runs, all at N = 66 or 96) was taken at the first
author's request, on a copy outside the results; no decision was taken from it, and the registered analysis and
rule are unchanged.
All 114 jobs ended with exit status 0, the last at 20:49 JST on 2026-12-11. Every run has 21 marks, no non-finite
replica and no saturated store. The background poll died before the end, so `compact` and the registered analysis
were run unchanged on 2026-12-14: outcome O2, f = 1.02 (95 % 0.86–1.25) for both errors, no inflation
(`results/v24.md`). The extra check-4 salts are kept apart in their own file, outside the compacted side records.

## 10. Decisions for the first author (recommendation first)

1. Name: "BGK in FP32 with the FP16C store of Lehmann et al." and "... with the FP16 store of Lehmann et al.", always
   with "without a correction" (§3.3); never "the scheme of Lehmann et al." or "Lehmann's store scheme".
2. The baseline stores f − w, their quantity (alternative: F = 36 (f − w), this paper's storage).
3. RtN starts dithered and shifted (`ysh = 1`) on the store's own grid, as G14 (iv) and l. 136 (alternative: no
   shift).
4. FP16C carries the outcome; IEEE FP16 reported beside (alternative: both stores must agree).
5. Interval rule of §5 without a margin; outcome caps of §6 with the exit O4; the abstract sentence under O2 decided
   by the first author after the result.
6. BF16: deferred until after the result (§7).
7. FP16S skipped on the range argument with check 4; their collision order and FMA not transcribed, check 6 instead
   (alternatives: FP16S as a third store, +34 / +69 core-h; a D2Q9 adaptation of their collision, 1–2 days).
8. Arm (a), both stores, all 19 conditions, with the FP16C rest cells doubled: 86–158 core-h, 14–26 h at 6 workers
   (alternative: registered counts only, 69–124 core-h, 12–21 h). Registered: 47 runs, the FP16C rest cells in two
   runs of the registered size (salts `v24k0`, `v24k1`); `v24_runs.py estimate` gives 84 / 155 core-h.
9. Start v24 (driver, analysis, checks, then the runs) after 1–8.

All nine approved as recommended on 2026-12-11; BF16 as in §7.

## 11. Post hoc: standard quantities (2026-12-14, not registered)

After the registered result, the first author decided to state the results in three quantities that are standard
for the lattice Boltzmann method. This is a change of measure made after the data were seen. The registered analysis
and its verdicts (`results/v24.md`, §5, §6) are unchanged and remain the record. The post hoc numbers go to
`results/v24_posthoc.md` and are computed from the existing records only, with no new runs.

At t = T = 1/(νk²), each replica is compared with its double-precision companion, as in the records:

- relative L2 error of the velocity, e_L2 = sqrt(mean over replicas of `erel`), the field error e_field of §5 unchanged;
- relative viscosity error δν/ν = −ln(1 + ΔA) per replica, with ΔA the recorded relative amplitude error at T
  (endpoint, no fit): mean with its standard error, and sd over replicas;
- phase error θ at T per replica, unwrapped over the marks as in the existing estimator: mean with its standard error,
  and rms (not mean-subtracted).

The two runs of a baseline cell are merged into one set of replicas, as in §5.

## 12. The paper (2026-12-14)

After seeing outcome O2, the first author made the comparison with the baseline the main comparison of the paper.
This goes beyond what §6 allows for O2 (one Table I column and at most three Sec. IV sentences) by about ten
sentences: two in the abstract, one in the Introduction, two in Sec. II B, about six in Sec. IV, one each in the
Discussion and the Conclusion. The paper states its results in the post hoc quantities of §11 (relative L2 error of
the velocity, viscosity error, phase error), not in the registered measures. The registered analysis and its
verdicts (`results/v24.md`) stay the record. The paper text is v24 (v24.1.0 onward), in this PR.
