# Registered criteria and their verdicts

One table of every criterion registered in this repository, with the result as recorded, the three-way verdict the
registered wording implies (pass / fail / inconclusive; other labels used in the notes are given in brackets), and
where the manuscript `paper/main.tex` (not in this public snapshot) (v10) reports it.  Data at main 5d1336b; compiled from the committed records
(`notes/*`, `results/*.md|json`, `paper/v10_numbers.tex`) without new runs; numbers recomputed from the JSON are marked
"(json)".  Manuscript macros are quoted by value.  Untoleranced predictions (WP0 §1-3, WP3 E/K numbers) are listed
only where a test refers to them.

Abbreviations: SRP = `notes/sr-law-predictions.md`, SRL = `notes/sr-law.md`, CXP = `notes/counterexamples-prereg.md`,
CX = `notes/counterexamples.md`, W1/W2/W3 = `results/sr_law_wp{1,2,3}.{md,json}`, CX_t = `results/counterexamples_t.{md,json}`,
Sec. III A-D = Protocol, SR, RZ, RtN; Tab. I = `tab:modes`; Sec. IV = Discussion; Tab. II = `tab:srtests` (App. A), App. B = `app:controls`, App. C = `app:rtn`, App. D = `app:scope`, App. E = `app:reg`.

## 1. SR law, WP0 registration (WP1/WP2 tests; SRP §2, §4)

| ID | registered criterion (source) | result | verdict | manuscript |
|---|---|---|---|---|
| T1 | Var(delta_k)/V at 0.2/0.6/1 decay times: pooled gm 0.9-1.11 and >= 90 % of 72 x 3 ratios inside the chi^2_31 interval (SRP §4) | gm 1.008; 195/216 = 90.3 % inside 0.565-1.556 (W1 json; registered text says 0.55-1.56) | pass | Tab. II (90 %, P) |
| T2a | ghost node rms (Pi, Q): within 20 % of prediction in >= 90 % of configurations, separately on 0.5 <= omega < 1 and 1.05 <= omega <= 1.99 (SRP §4) | Pi 87.5 % (sub, n 16) / 97.9 % (over, n 48); Q 87.5 % / 97.9 %; gm 1.09 / 1.09 (Pi), 1.10 / 1.06 (Q) (W1 json) | fail | Tab. II (88 %, 98 %, F) |
| T2b | same test, second clause: "and never off by more than 40 %" (SRP §4) | max deviation Pi 0.30 (sub), 0.75 (over, bf16 omega 1.98 N 128); Q 0.29 / 0.69 (W1 json) | fail | not reported (Tab. II gives only the 20 % clause) |
| T3 | lag-one autocorrelation (ghost at k, node Pi, node Q) within 0.05 in >= 90 % of configurations (SRP §4) | Pi 87.5 %, Q 76.4 %, ghost_k 51.4 % (W1 json) | fail | Tab. II (51-88 %, F) |
| T4 | momentum spectrum j = 2..min(8, N/2): pooled gm 0.85-1.18 and each configuration 0.75-1.33 (SRP §4) | gm 1.030; 97.2 % of configurations inside, range 0.79-2.00 (W1 json) | fail | Tab. II (97 %, F) |
| T5 | N exponent of sd(delta_k) at fixed omega: replica-bootstrap interval contains the predicted slope on >= 80 % of 18 lines (SRP §4) | 14/18 = 78 % (misses fp16 omega 0.8, 1.98) (W1 json, SRL §2) | fail | Tab. II (78 %, F) |
| T6 | sd(beta)/sd_pred within 0.8-1.25 at >= 80 % of points and pooled gm 0.9-1.11; same test for Var(A/A64 - 1)/V (SRP §4) | sd: gm 1.028, 182/196 = 92.9 %; Var: gm 1.064, 88 % inside chi^2 (W2 json) | pass | Sec. III B text and Tab. II (93 % of 196, P) |
| T7 | |mean beta - V/3| <= 3 se at >= 90 % of points (SRP §4) | 183/196 = 93.4 % (W2 json).  The code that computed the test (`sr_law.py` l. 371) predicts mean = V/2 = Var/3 (json: bias_pred/V_pred 0.46-0.53, bias_pred/sd_pred^2 0.33-0.35); the notes and Eq. (1) print V/3.  No power: max bias_pred/se = 0.97, and a zero mean passes at 180/196 = 91.8 % (json) | pass (no power) | Sec. III B text and Tab. II (93 %, P); V/2 vs V/3 and power not reported |
| T7b | over-damping at chi <= 0.03 counts as "predicted" only if it passes T7 there; above 3 se of V/3 is "something else" (SRP §3, §4) | r = 2.56: |z| <= 2.3 for omega <= 1.95; bf16 omega 1.98 z 3.5, 3.1; r = 20.48 bf16 omega >= 1.7 far above (e.g. +0.77 vs 0.034) (SRL §3) | fail (in the drift corner) | App. A ("beyond the linear theory"), verdict not named |
| T-range | "A failed T1, T2, T6 or T7 over a contiguous omega range is a failure of the linear theory in that range" (SRP §4) | T2 fails on 0.6-0.8 (20 % clause) and at omega > 1 (40 % clause); per omega in bf16 1.9 / 1.95 / 1.98: T6 75 / 62 / 62 % within band, T7 75 / 62 / 38 % (W2 json) | fail (linear theory fails for ghost rms; and for beta in bf16 omega >= 1.9) | not reported as a registered failure; App. A calls the failures "narrow" |
| T8 | sd(r 2.56)/sd(r 20.48) within 0.8-1.25 at >= 80 % of matched pairs (SRP §4) | 79/98 = 80.6 %, gm 0.945 (W2 json) | pass | Tab. II (81 %, P) |
| T9 | empirical 95 % single-run chi within a factor 1.5 of 576 (2305) kappa eps/N (SRP §4; no fraction registered) | 21/29 = 72 % of crossing columns, ratios 0.28-1.88; notes add "pass needs 90 %" (W2 json, SRL §3) | fail | Tab. II ("at >= 90 %", 72 %, F) |
| NaN | (no registered rule) 8 WP2 points lost replicas to NaN beta (amplitude sign change in the window), all bf16 r 20.48 or chi 0.01 omega >= 1.7 | 16/64 to 63/64 finite; counted in the 196: 1 point (chi 0.01 N 41 omega 1.98 r 20.48, 16 reps) passes T6 and T7, 7 points fail both (ratio_sd 1.58-3.43, z 3.5-5.8) (W2 json) | as counted | not reported |
| LT | long-time state: "bf16: no floor; A/A64 - 1 keeps an sd of sqrt(V(t))" (SRP §2, qualitative, not in §4) | floor after 3-5 decay times: bf16 4e-5 (omega 1.5) and 2.3e-4 (1.9) (SRL §4) | fail [notes: "FAILS"] | App. A and Sec. IV report the floor; not as a failed registered prediction |
| RtN-c | RtN contrasts: "measured only; no SR prediction applies" (SRP §4) | mean beta -0.16, -0.78 (SRL §2) | (no criterion) | Sec. III D, App. C |

## 2. SR law, WP3 addendum (SRP addendum 2026-11-13)

| ID | registered criterion (source) | result | verdict | manuscript |
|---|---|---|---|---|
| F1 | per form, sd/sd_pred within 0.8-1.25 at >= 80 % and pooled gm 0.9-1.11 (SRP E) | horner gm 1.000, 94.4 %; split 1.033, 90.7 %; linear 1.046, 96.3 % (W3 json) | pass | not reported |
| F2 | per form, |mean - V/3| <= 3 se at >= 90 %; for linear also at every drift-corner point (SRP E) | 92.6 / 94.4 / 100 %; linear drift corner 8/8 (z -2.4 to +1.5) (W3 json; SRL §7.4 says "12/12") | pass | App. A (drift vanishes with linear eq.), verdict not named |
| F3 | paired gm sd_v/sd_horner within 10 % of predicted 0.978 (split), 0.930 (linear), both formats pooled (SRP E) | split 1.010 (0.965-1.062); linear 0.972 (0.903-1.038) (W3) | pass | Tab. II (criterion worded "sd ratio interval contains prediction", P); Sec. III B |
| S-Kn | d ln sd / d ln Kn at fixed N (omega > 1.05): line interval contains its prediction (-0.60 to -0.61) on >= 80 % of lines, for sd(beta) and sd(dA_1) (SRP S) | beta 5/8 = 62 %, pooled -0.665 (-0.692 to -0.631); dA_1 6/8 = 75 %, -0.660 (-0.688 to -0.630); predicted -0.609 (W3) | fail | Tab. II (beta only: -0.665; 62 %, F); dA_1 not reported |
| S-N | d ln sd / d ln N at fixed omega (pred 0.40-0.53): same rule, sd(beta) and sd(dA_1) (SRP S) | beta 15/18 = 83 %, pooled 0.516 (0.474-0.556); dA_1 14/18 = 78 %, 0.511 (0.474-0.545) (W3) | fail [notes: "narrowly"] | Sec. III B reports dt^-0.258 (-0.278 to -0.237) as agreement; failure not reported |
| P-var | FP32: Var(dA_1)/V inside chi^2_63 at all four points (SRP P) | 0.70, 0.80, 0.92, 0.79 in 0.68-1.38 (W3) | pass | not reported |
| P-sd | FP32: sd(beta)/sd_pred within 0.8-1.25 at all four points (SRP P) | 0.94, 0.93, 0.97, 0.796 (W3 json 0.7957) | fail | Tab. II ("0.80-0.97", F); App. A "misses by 0.004" |
| L-u0 | new configuration N 64 omega 1.2 r 20.48, bf16: u0_meas/u0_pred within 0.67-1.5 (SRP L) | 1.099 (W3 json) | pass | not reported |
| L-floor | same, bf16: floor_meas/floor_pred(u0_meas) within 0.67-1.5 (lambda t >= 9) (SRP L) | 1.496 (W3 json); all five bf16 configurations 1.38-1.65 | pass (at the edge) [table label "L"] | App. A: floor "about 1.5 times above its estimate"; registered pass not stated |
| FD-floor | FTCS: SR floor predicted for m != 0; measured/predicted within 0.67-1.5, both formats (SRP FD) | 0.20, 0.13 (fp16 m 0.25, 1); 0.08, 0.06 (bf16) (W3) | fail | App. A and Sec. IV: "the finite-difference scheme has none"; not as a failed prediction |
| FD-m0 | FTCS m = 0: measured floor below 1 % of the m = 0.25 value (SRP FD) | fp16 1.6 %, bf16 0.5 % (both at the fp64 measurement level 4.5e-7) (SRL §7.4) | fail (fp16) | not reported |

## 3. Counterexamples A-F (CXP, commit dc99bbf)

| ID | registered criterion (source) | result | verdict | manuscript |
|---|---|---|---|---|
| A-th | sd/sd_pred within 0.8-1.25 at >= 80 % of each scheme's points (CXP A) | FTCS d 92 / 97 % (fp16 / bf16), a 94 / 81 %, w (valid points only) 100 / 88 %, D1Q3 98 / 92 % (CX_A) | pass | Tab. II, App. B (95, 88, 95 %) |
| A-lit | (S3) literal: FTCS d |s| <= 0.5 on every chi line; else narrowed (CXP A) | chi 0.03: +1.81 (1.47-2.13), +1.52 (1.19-1.87); chi 0.3, 3: |s| <= 0.10 (CX_A json) | fail [narrowed] | Sec. III B ("for chi >= 0.3 no dependence"; x4-10 at 0.03) |
| A-opp | "opposite direction": FTCS d pooled |s| <= 0.5 or s > 0, interval excluding -1 (CXP A) | pooled +0.565 (0.424-0.706) (CX_A json) | pass [survives] | Sec. III B, Tab. I |
| A-fals | (S3) falsified if FTCS d s <= -1 (CXP A) | not met | pass | (implied) |
| A-arith | if FTCS a or w has |s| > 0.5 with interval excluding 0: report "between arithmetics" for that sign and strength (CXP A) | FTCS a pooled +0.684 (0.529-0.847); chi 0.03 lines +1.81, +1.66 (CX_A json) | fail (clause triggered; not applied in CX) | not reported |
| A-kin | D1Q3 s <= -1 supports "kinetic"; |s| <= 0.5 narrows (CXP A) | pooled -1.89 (-2.04 to -1.72) | pass | Sec. III B |
| B-rep | factor reproduced if f(D2Q9 standard) in 1.7-2.3 (CXP B) | 2.01, 2.01 (CX §2) | pass | Sec. III D, App. C |
| B-quad | "produced by the quadratic term" if f(D2Q9 linear) <= 1.3 in both formats (CXP B) | 3.16, 2.72 | fail | Sec. III D (quadratic term lowers it) |
| B-pop | "population/moment representation" if f(linear) >= 1.6 and f(D1Q3) >= 1.6 in both formats (CXP B) | D1Q3 2.28, 2.20; linear 3.16, 2.72 | pass | Sec. III D, App. C |
| B-s6 | "moment sum and division alone" if also f(s6) >= 1.6 (CXP B) | 1.55, 1.44 | fail | Sec. III D, App. C (numbers) |
| B2-q | D1Q3 q >= 0.2 with interval excluding 0: linear kinetic scheme has the RtN Kn dependence; |q| <= 0.1: needs D2Q9 arithmetic (CXP B) | q = 0.13 (0.06-0.17) fp16, 0.13 (-0.29-0.17) bf16 (CX §2) | inconclusive (between thresholds) | Sec. III D reports 0.13-0.16 as "needs the quadratic term"; thresholds not stated |
| C-th | SR sd/sd_pred within 0.8-1.25 at >= 80 % (CXP C) | 33/33, gm 0.998 (CX_C) | pass | Tab. II, Sec. III B |
| C-fit | kappa = c omega+^a omega-^b; predicted a -0.06, b +1.94, "carried entirely by the odd rate" (CXP C) | a +0.01 (-0.40 to 0.38), b +1.76 (1.40-2.12) (v10_numbers) | pass ["free rate only": narrows the name] | Sec. III B |
| C-rtn | RtN: "viscosity only" / "free rate only" (either narrows) / "both rates" (CXP C) | both rates; additive effects omega+ 1.37 / 0.35, omega- 1.18 / 1.02 (fp16 / bf16) (CX §3) | pass (no narrowing from RtN) ["both rates"] | Sec. III D |
| D-ax | SR 2D axis: sd/sd_pred within 0.8-1.25 at >= 5 of 6 (CXP D) | 6/6, 0.82-1.02 | pass | Tab. II, App. D |
| D-ob | SR oblique: within 0.67-1.5 at >= 5 of 6, omega ordering kept (CXP D) | 3/6 (0.66, 0.75, 0.63; 1.07, 0.65, 0.92), ordering kept (CX §4) | fail [Tab. II "L (limit)"; CX "narrowed"] | Tab. II (3/6, L), App. A, App. D |
| D-dmg | RtN damage: q below half the column's with interval excluding it, or q <= 0, in 2D axis or oblique (CXP D) | met in bf16: 2D q 0.21 (0.06-0.32) vs column 0.44 (0.39-0.90); fp16 2D no stall for chi >= 0.1 (CX §4) | fail [narrowed severely] | App. D (numbers); registered verdict not named |
| D-fals | falsified as a general statement if 2D axis q interval contains 0 in both formats (CXP D) | not met (bf16 excludes 0; fp16 no threshold to fit) | pass | (implied) |
| E-sr | SR sd/sd_pred within 0.8-1.25 at >= 80 % (CXP E) | 13/14 (only bf16 U0x = 10U 0.763 outside; bf16 rho0 1.1 0.849 inside) (CX_E json); CX §5 says 12/14 | pass | Tab. II (13/14), App. E erratum |
| E-rtn | RtN survives if per case q within 0.2 of rest q (or intervals overlap) and chi50 increases with Kn (CXP E) | fails: U0y fp16 no threshold; rho0 1.01 bf16 q 0.12 (0.04-0.27) vs 0.47 (0.43-0.52); rho0 1.1 non-monotone; U0x 10U out of range (CX §5) | fail [narrowed] | App. D (numbers); registered verdict not named |
| F-sr | SR within 0.8-1.25 at >= 5 of 6 (CXP F) | 6/6, 0.91-1.15 | pass | Tab. II, App. D |
| F-rtn | RtN survives if ratio within 0.8-1.25 (or interval overlaps) in >= 80 % of cells; narrowed if >= 20 % outside (CXP F) | 8/34 = 24 % outside, all below (0.18-0.79) (CX §6) | fail [narrowed] | App. D |

## 4. Counterexamples H (RZ) and R (CXP addenda, commits d1bac4e, 324eca7)

| ID | registered criterion (source) | result | verdict | manuscript |
|---|---|---|---|---|
| H1-pass | count: c_meas/c_pred within 0.9-1.1 at >= 80 % of evaluated points, first passage (CXP H) | 83.3 % of 48, gm 1.02 (CX_H json) | pass | Sec. III C (83 % of 48) |
| H1-win | same, window fit (CXP H) | 76.9 % of 26, gm 1.05 | fail [narrowly] | Sec. III C (77 % of 26, "missed narrowly") |
| H1-est | window and first passage agree within 10 % where both evaluated (CXP H) | 26/26, gm 1.01 | pass | App. B (26 of 26) |
| H1-prop | proportional law survives if c/omega (fp32 and fp16 points with beta < 0.5) varies by <= 10 % over omega 0.6-1.9 (CXP H) | fp32 6.21-7.64 (notes "±12 %" = 50(max/min - 1); 10.3 % by half-range/midpoint, json); fp16 6.40-8.29 (±15 %) | fail | Sec. III C ("affine, not proportional") |
| H1-aff32 | affine law survives if B = (c - kappa_post)/omega varies by <= 10 % (CXP H) | fp32 6.21-6.71 (±4 %) | pass | Sec. III C, Tab. I |
| H1-aff16 | same, fp16 | 6.16-7.42: 10.2 % by the notes' metric ("±10 %, at the limit"), 9.2 % by half-range/midpoint (json) | inconclusive (metric-dependent) | Sec. III C (range only) |
| H1-affbf | same, bf16 | 6.33-7.84: 11.9 % (notes "±12 %, FAIL"), 10.7 % half-range (json) | fail | Sec. III C (range only); failure not stated |
| H2 | "unlike FD" for RZ survives if c_FD < 0.2 c_LBM on every line and pooled slope d ln c_FD / d ln(Kn + 1/2) in -0.5..+0.5 (CXP H) | c_FD 0.42-0.83, 4-17 % of LBM; pooled +0.21 (CX §7) | pass | Sec. III C (3-17 %), App. B |
| H3 | measured c_form/c_horner within 10 % of predicted ratio (CXP H) | split 16/16 (passage), 6/7 (window); linear 3/16, 2/7 (json, ratio-based); CX §7 quotes c/c_pred 53 % / 61 % | fail (linear) | App. B ("missed its tolerance (it overstates the change)") |
| H3-size | "tens of per cent" if measured ratio departs from 1 by >= 10 %; "a few per cent" if within 5 % (CXP H) | split 0.80-0.95, linear 0.75-0.84 | pass ["tens of per cent"] | Sec. III C, Tab. I |
| H4 | fp32 c within 10 % of 16-bit c at the same omega (CXP H) | 0.92, 0.93, 1.01 (omega 0.6, 1, 1.5) | pass | Sec. III C, Tab. I |
| R1/R5 | RtN chi50 rot/col, ref/col: 95 % interval contains 1 or within 0.8-1.25; falsified if >= 2 of 6 outside with intervals excluding 1 (CXP R) | 10 estimable ratios 0.71-1.11, every interval contains 1 (CX §7b) | pass | App. D |
| R2 | SR sd_rot/sd_col within 0.85-1.18 at >= 5 of 6 (CXP R) | 4/6 (1.30 fp16, 0.84 bf16 at omega 1.9) | fail | Tab. II (4/6, F) |
| R3 | RZ c_rot/c_col within 0.97-1.03 at 3 of 3 (CXP R) | 0.99, 1.00, 0.98 (passage); 0.98, 1.00, 0.97 (window) | pass | App. D |

## 5. Short tests (v10) and RZ scan

No registration.  `notes/v10-short-tests.md` (tests 1, 2), `notes/rz-scan.md` and `notes/rz-feasibility.md` state no
criterion before their runs; `notes/amplitude-order.md` neither.  The manuscript says the RZ count at omega >= 1.5
was made after its scan (Sec. III A).  The only registered RZ criteria are those of test H (section 4 above).

## 6. Step tests and other older registrations

The "two step tests" (v10-claims aa6) are `notes/kinetic-prereg.md` (commit 82a0bf3) and `notes/intmap-prereg.md`
(commit 1212bda).  Neither is in v10; both are in `paper/reserve/v9/main_v9.tex` (not in this public snapshot).

| ID | registered criterion (source) | result | verdict | manuscript |
|---|---|---|---|---|
| K-prim | per format: confirmed if F_T >= 0.75, F_T - F_C >= 0.5, Fisher p < 0.01; partly if F_T - F_C >= 0.25, p < 0.05; refuted otherwise; overall confirmed only if both (kinetic-prereg §d) | fp16 19/21 vs 0/27, p 2e-11 (confirmed); bf16 13/20 = 0.65 vs 0/29, p 3e-7 (partly) (`notes/kinetic-collapse.md` §5) | fp16 pass; bf16 and overall inconclusive ["partly confirmed"] | not reported (v9 reserve) |
| K-bits | jump falls with significant bits of sigma: Spearman, one-sided p < 0.05 (§e1) | rho -0.51, p < 1e-4 | pass | not reported |
| K-drift | negative slope between teeth: binomial vs 1/2, p < 0.05 (§e2) | 38/52, p 0.0006 | pass | not reported |
| I-prim | per format: supported if >= 75 % of S positions (c <= 3) step and <= 25 % of controls; refuted if < 50 % S or > 50 % controls; partly otherwise (intmap-prereg §d) | fp16 5/8 S, 1/19 controls; bf16 4/8, 2/19; sixths (c = 3) 0/6 (`notes/integer-recursion.md` §4) | inconclusive ["partly supported", both formats] | not reported |
| I-e1 | strength falls with c: Spearman, one-sided permutation p < 0.05 (§e1) | -0.80 (p < 5e-5) fp16, -0.60 (p 6e-4) bf16 | pass | not reported |
| I-e2 | ties: median phi in [0.2, 0.8] at representable positions, outside at non-representable ones (§e2) | representable 0.66 / 0.60 (pass); non-representable 0.32 / 0.47, 3 pairs per format (fail) | fail (second half) | not reported |
| fp32 | kinetic-prereg rule re-applied to an fp32 design (`notes/fp32-map.md` §5): 6/6 teeth vs 0/4 controls, p 0.005 | not a registration (v10-claims ac4: "exploratory") | (none) | not reported |

## Tally

Counted rows with a verdict (the NaN, RtN-c and fp32 rows excluded): pass 36, fail 28, inconclusive 4
(K-prim counted once as inconclusive).  Of the 28 failures, Tab. II carries 9 (T2a, T3, T4, T5, T9, S-Kn, P-sd, D-ob as
"L", R2); App. B / Sec. III C carry H1-win and H3; the others are reported as narrowings or numbers without the
registered verdict, or not at all.

## Discrepancies

1. **T2 second clause.**  "Never off by more than 40 %" fails (max 0.75 Pi, 0.69 Q, at omega > 1); Tab. II lists only
   the 20 % clause, and SRL §2 calls T2 a narrow fail.
2. **Range rule.**  SRP §4 makes a failed T2/T6/T7 over a contiguous omega range a failure of the linear theory there.
   T2 fails on 0.6-0.8, and T6/T7 fail per omega in bf16 omega 1.9-1.98 (62-75 %, 38-75 %).  The manuscript calls the
   failures "narrow" and does not apply the rule.
3. **T7 bias.**  The registered code predicts mean V/2 = Var/3; SRP, SRL and Eq. (1) print V/3 (= Var/4.5).  The test
   has no power: predicted bias <= 0.97 se everywhere, and a zero mean passes at 91.8 % (180/196).
4. **T9 fraction.**  The registration gives "within a factor 1.5" without a fraction; SRL and Tab. II add ">= 90 %".  It
   fails either way (72 %).
5. **NaN points.**  8 WP2 points lost 1-48 of 64 replicas to NaN beta; they are kept in the 196 (1 passes, 7 fail T6
   and T7) without mention in SRL or the manuscript.
6. **S-N slope.**  The registered N-slope test fails (dA_1 14/18 = 78 %).  Sec. III B presents dt^-0.258 as agreement
   with Croci-Giles and Tab. II has no row for it ("N_y exponent" there is T5).
7. **S-Kn slope.**  Tab. II gives the sd(beta) line count (62 %) only; sd(dA_1) (75 %) is not reported.
8. **Floors.**  WP0 registered "bf16: no floor" (fail).  WP3 registered an FTCS floor (fail, 0.06-0.20) and the LBM
   floor ratio (pass at 1.496 of 1.5).  App. A and Sec. IV report "a floor appears" and "the finite-difference scheme
   has none" as findings, without saying that two registered predictions failed and one passed at the edge.
9. **F1, F2, P-var, L-u0 not in Tab. II** (all pass), and F3's criterion is reworded there ("interval contains
   prediction" instead of "gm within 10 % of the predicted gm").  Both readings pass.
10. **F2 drift-corner count.**  SRL §7.4 and §7.5 say "12/12"; the registered corner (r 20.48, omega > 1.85,
    chi <= 0.3) has 8 linear points in W3 (all pass).
11. **P-sd display.**  Tab. II prints the FP32 range as 0.80-0.97 (rounded from 0.796) next to "F".
12. **E-sr count.**  CX §5 says 12/14; the JSON gives 13/14 (0.849 is inside).  The manuscript corrects this (App. E).
13. **A-arith clause.**  FTCS a has |s| > 0.5 with an interval excluding 0 (pooled +0.684), which by CXP A requires the
    statement "between arithmetics, not between kinetic and macroscopic schemes" for the positive sign.  CX does not
    apply it; the manuscript does not mention it (FTCS d shows the same positive slope).
14. **B2 thresholds.**  D1Q3 q = 0.13 falls between the registered 0.1 and 0.2 thresholds (inconclusive; bf16 interval
    contains 0).  Sec. III D uses it for "the dependence needs the rounded quadratic term", which the registered rule
    does not deliver.
15. **Narrowing verdicts not named.**  D-dmg, E-rtn and F-rtn are reported in App. D as numbers; the registered
    verdicts ("damage criterion met", "narrowed") are not stated.  D-ob is labelled "L (limit)" in Tab. II; by the
    registered criterion it is a fail (3/6 vs >= 5/6).
16. **H1 affine B in bf16.**  B varies by more than 10 % (10.7-11.9 % by either metric): fail.  Sec. III C gives the
    ranges only.  The "±" metric differs between CX (50(max/min - 1)) and `v10_numbers` (half-range/midpoint), which
    decides fp16 (10.2 % vs 9.2 %) and brings fp32 c/omega to 10.3 %.
17. **H3 metric.**  The registered criterion compares ratios c_form/c_horner with the predicted ratios; CX §7 quotes
    c/c_pred per point (53 % / 61 %).  Ratio-based: split 16/16 and 6/7, linear 3/16 and 2/7 (json).  Fail either way,
    carried by the linear form.
18. **H2 percentage.**  CX §7 gives c_FD = 4-17 % of the LBM value; the manuscript macro gives 3-17 %.
19. **Number of registrations.**  Sec. III A and App. E list three sets (SR law, controls with RZ below 1.5, rotation);
    the two step-test registrations (82a0bf3, 1212bda) are not mentioned (their results are not in v10).
20. **T1 interval.**  SRP registers the chi^2_31 interval as 0.55-1.56; W1 uses 0.565-1.556 (the exact value).
    No effect on the verdict.
