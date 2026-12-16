# v14 (preliminary): results against the registration

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


Registration `notes/v14-highomega-prereg.md` (c51f2d3, pushed before any run of blocks R and Q). Diagnosis of the
high-omega behaviour: `notes/v14-diagnosis.md` (post hoc). Each block is a section of its own. Flow throughout: the
decaying shear wave (unforced Kolmogorov-type flow) u_x = U sin(k y), k = 2π/N_y, D2Q9, populations stored as
36 (f − w); every operation rounded by SR unless stated; fp64 companion from the same initial state.

Names used in the registration, with what they mean: "v13 square cells" = the N_x × N_y = N × N cases of
`notes/v13-square.md`: 38 × 38 (k = 2π/38, U = 0.02 and 0.08, 2 − omega = 0.0501), 24 × 24 (2π/24, U = 0.08, 0.0203),
66 × 66 (2π/66, U = 0.08, 0.0504; BF16 and FP16); "columns" = N_x = 1 lattices 1 × N_y; "N_x = 1 cells" of block R =
1 × 38 (2π/38, U = 0.02 and 0.08, 2 − omega = 0.0500, BF16) and 1 × 96 (2π/96, U = 0.08, 0.0200, FP16).

## R — why the walk law is low for BGK

Records `results/v14R_traj.jsonl` (16 runs, salt `hw14R`), analysis `scripts/v14_highomega.py analyse-R` →
`results/v14R.md`, `results/v14R.json`. N × N: 8 replicas per run for the trajectory sampling; the reference theta is
v13's measured value (16–32 replicas). 1 × N_y: 32 replicas, own theta.

| criterion | registered | result | verdict |
|---|---|---|---|
| R1 BGK | W = (pred_traj / pred_once)² in [1.3, 2.3] at ≥ 4 of 5 | 2.02, 1.29, 1.58, 1.88, 1.29: 3/5 | **fail (narrowly: the two misses are 1.29)** |
| R1 projected | W in [0.8, 1.25] at ≥ 4 of 5 | 1.06, 1.01, 0.95, 1.03, 1.03: 5/5 | pass |
| R2 BGK | theta(v13) / pred_traj in [0.8, 1.25] at ≥ 4 of 5 | 1.08, 1.24, 0.90, 0.85, 1.12: 5/5 (geometric mean 1.03; with pred_once 1.13–1.54, gm 1.30) | pass |
| R2 projected | same | 0.98, 0.94, 1.25, 1.16, 0.62: 4/5 (the miss is 66 × 66 FP16, v13's S1 miss) | pass |
| R3 | pred_once / pred_v13 in [0.8, 1.25] at ≥ 8 of 10 | 0.97–1.04: 10/10 | pass |
| F_R | BGK W < 1.2 at ≥ 3 cells with theta(v13)/pred_v13 ≥ 1.15 | no cell | not fired |

The kick variance D of BGK sampled from the SR replicas' own states grows along the run relative to D sampled from the
fp64 trajectory rounded once: D_traj / D_once ≈ 1 at t = 0 and 1.3–4.5 at one decay time on N × N (1.5–2.1 on
1 × N_y); for the projected collision it stays at 0.83–1.25. With D_traj the walk law predicts BGK's theta at one decay
time within 0.85–1.24 on all five N × N cases (and 0.83–1.24 on the three 1 × N_y cases), so v13's BGK excess (1.18–1.54
on N × N, the post hoc "1.7 in variance") is the state dependence of BGK's D along the 16-bit trajectory, as the
mean-independence of SR requires; the registered W band was missed only because W is 1.29 rather than ≥ 1.3 at two
cases (38 × 38 at U = 0.02 and 66 × 66 FP16). What in the 16-bit state raises BGK's D is not established here.

Effect on v13 claims: K11 and K16 ("BGK sits 1.08–1.54 / 1.18–1.54 high; cause not established") can be narrowed to "BGK
sits high because its kick variance along the 16-bit trajectory exceeds the variance sampled from rounded fp64 states
(×1.3–4.5 by one decay time); with D sampled along the trajectory the law holds for BGK too (0.85–1.24)".

## Q — a realizable correction of the total momentum

Records `results/v14Q_runs.jsonl.gz` (24 runs, salt `hw14Q`), analysis `scripts/v14_highomega.py analyse-Q` →
`results/v14Q.md`, `results/v14Q.json`. N_x × N_y = 24 × 24 (k = 2π/24, 2 − omega 0.0203) and 38 × 38 (k = 2π/38,
0.0501), BF16, U = 0.08, every operation by SR, 32 replicas, one decay time. Every n steps the total momentum (exact sum
of the stored values) is compared with its initial value and the defect is added back, spread with the equilibrium
weights, by SR or RtN. Ratio = theta_rms / theta_rms of the uncorrected arm, same lattice and collision.

| criterion | registered | result | verdict |
|---|---|---|---|
| Q1 | SR n = 1, 16: projected ≤ 0.3, BGK ≤ 0.6 at both lattices | projected 0.037, 0.038 (24 × 24), 0.058, 0.067 (38 × 38); BGK 0.127, 0.144, 0.164, 0.173 | pass |
| Q2 | SR n = 256: projected ≤ 0.5 | 0.045, 0.049 | pass |
| Q3 | RtN n = 1, 256: projected ≤ 0.5; RtN n = 1 ≥ 1.5 × SR n = 1 | (a) 0.043, 0.061, 0.056, 0.069; (b) RtN / SR 1.16, 0.96 | **fail** (part a pass, part b fail: RtN works as well as SR) |
| Q4 | SR n = 1: rms dJ_y ≤ 0.2 × uncorrected | 0.0007–0.0013 | pass |
| Q5 | SR arms: mean dA within 3 se of uncorrected; rms dM ≤ 2 × | \|z\| ≤ 0.8; dM ratio 0.72–1.26 | pass |
| F_Q | SR n = 1 projected ratio > 0.6 at either lattice | 0.037, 0.058 | not fired |

A correction that a 16-bit code can make (two double scalars per replica: the exact totals) removes the walk of the
mean flow. With the projected collision it cuts theta 15–27-fold, to 0.0018–0.0044 rad, whatever the period from n = 1
to 256 steps. With BGK the cut is 5.8–7.9-fold, to 0.024–0.077 rad, because BGK's error is mostly across-amplitude
noise (v13 T4a: 0.09–0.23 rad). The totals stay at their initial values to within 0.4–1.4 eps at n = 1, against
311–2013 eps uncorrected. Between corrections they walk back by about sqrt(n) of the per-step kick: rms dJ_y is 7–10 eps
at n = 16 and 21–41 eps at n = 256 for projected, 58–63 and 146–161 for BGK. Neither the amplitude (dA) nor the mass
(dM) changes beyond the uncorrected spread. The correction survives RtN: RtN n = 1 is 0.96–1.16 times SR n = 1 for
projected and 1.0–1.6 times for BGK. The prior expectation (registered as falsified by the smoke) and the registered
"partly" (part b) both miss. The per-population correction is far below half an ulp of a typical stored population, but
with storage shifted to deviations from rest many populations are small enough that it is not lost.

Effect on v13 claims: K12 (the walk is the cause) gains a realizable intervention, and K15 ("no collision removes the
floor of the walk") can add "a total-momentum correction from the exact sums does, by RtN or SR, at any period up to
256 steps". No claim is contradicted.

## P — FP32 arithmetic with one store rounding to 16 bits

Records `results/v14P_runs.jsonl.gz` (20 runs, salt `hw14P`), analysis `scripts/v14_highomega.py analyse-P` →
`results/v14P.md`, `results/v14P.json`; registration prereg §7 (dc895c6, before any run). The collide-stream update in
FP32 RtN, then the populations (36 (f − w)) rounded once to BF16 or FP16 by SR (P-SR) or RtN (P-RtN). Cells: the five
v13 N × N cells (24 × 24, k = 2π/24, U = 0.08, 2 − omega 0.0203; 38 × 38, 2π/38, U = 0.02 and 0.08, 0.0501; 66 × 66,
2π/66, U = 0.08, 0.0504, BF16 and FP16), U k / (2 − omega) = 0.07–1.03; and FP16 24 × 24, 2π/24, U = 0.01, 2 − omega
0.0020 (1.31). One decay time. Pi = theta_rms(P-SR BGK) / v13's 16-bit SR irb theta_rms at the same cell; Pi_J the same
with rms dJ_y.

| criterion | registered | result | verdict |
|---|---|---|---|
| P1 | D0 / store floor in [0.8, 1.25] at ≥ 4 of 5 | 0.88, 0.96, 0.96, 0.92, 0.84: 5/5 | pass |
| P2 | Pi: gone [0.7, 1.4] at ≥ 4/5; survives ≥ 2 at ≥ 3/5 | 0.91, 0.85, 1.05, 1.32, 1.14: 5/5 | **gone** |
| P3 | Pi_J: same bands | 1.12, 0.80, 1.08, 1.33, 1.17: 5/5 | **gone** |
| P4 | law in [0.8, 1.25] at ≥ 4/5 and W in [0.8, 1.25] at ≥ 4/5 | law 0.94, 0.94, 1.02, 1.32, 1.26 (3/5); W 0.95–1.12 (5/5) | **fail** (law at both 66 × 66) |
| P5 | irb/BGK in [0.7, 1.4] 3/3; TRT / v13 TRT floor in [0.7, 1.4] 3/3 | 0.98, 1.29, 0.89; 1.07, 1.12, 1.10 | pass |
| P6 | P-RtN mean dA ≥ +0.3 at ≥ 4/5; P-SR \|dA\| ≤ 0.05 at ≥ 4/5 | RtN −0.047 to −0.001; SR ≤ 0.0013 | **fail** (RtN part) |
| P7 | 2e-3 cell: (a) 16-bit BGK/irb ≥ 3; (b) P-SR BGK / 16-bit irb in [0.7, 1.4]; (c) law; (d) 0 non-finite; (e) P-RtN dA ≥ 0.3 | (a) 4.33; (b) 0.66; (c) 1.00; (d) 0; (e) −0.002 | a, c, d pass; b, e fail |
| F_P | Pi ≥ 2 at ≥ 3/5 | none | not fired |

The BGK write-back penalty does not survive one store rounding after FP32 arithmetic: P-SR BGK sits at the level of
v13's 16-bit increment collision (Pi 0.85–1.32; v13's 16-bit BGK was 4.5–6.0), and so does the walk of the mean flow
(Pi_J 0.80–1.33). Single-step D is the store floor (P1), D does not grow along the trajectory (W 0.95–1.12, against
1.3–4.5 for 16-bit BGK in block R), and the collision form no longer matters beyond the floor of the stored state
(P5; TRT keeps its own, higher floor). The law misses at the two 66 × 66 cells (1.26, 1.32, 16 replicas each, so ≈ ±18 %
sampling error; v13's projected collision also missed at 66 × 66 FP16). At 2 − omega = 0.0020 the same holds: P-SR BGK
equals the law (1.00) and is 0.66 times 16-bit SR irb, which itself sits 1.48 times its law there; (b) misses because P
beats the 16-bit increment collision, not because a penalty remains.

The registered prediction for P-RtN (the store stalls the decay, mean dA ≥ +0.3) is wrong. P-RtN BGK decays like fp64
(mean dA −0.002 to −0.047, a slight excess decay that grows with time and is largest for BF16 66 × 66) and its theta is
0.45–0.76 of v13's 16-bit irb, below P-SR. Post hoc reading, not tested: near omega = 2 the post-collision population is
roughly 2 f_eq − f, a change of order f per step rather than a small increment, so a single RtN store does not lose it.

Effect on v13 claims: K11/K16 (BGK sits high) can add "the excess comes from rounding inside the 16-bit update: with
FP32 arithmetic and one 16-bit store per step BGK falls to the increment-collision level and its D stays at the store
floor". K15 (the floor of the walk) holds: what remains under P is the store floor. Nothing is contradicted. Core-hours:
7.2 (run seconds).

## S, T, B — filling the map

Records `results/v14M_runs.jsonl.gz` (62 runs, salt `hw14M`) and `results/v14M_trunc.jsonl.gz` (136 fp64 runs), analysis
`scripts/v14_highomega.py analyse-M` → `results/v14M.md`, `results/v14M.json`; registration prereg §8 (6bc085e, before any
run; analysis 2640f12, before the results). Flow: the decaying shear wave u_x = U sin(k y), k = 2π/N_y; 32 replicas per
run. "FP32 arithmetic" = the update in FP32 RtN, then one rounding of the populations to the 16-bit format (SR store or
RtN store). N × N conditions: BF16 24 × 24 (U = 0.08, 2 − omega 0.0203), BF16 38 × 38 (U = 0.08 and 0.02, 0.0501),
FP16 38 × 38 (U = 0.08, 0.0501). Two changes of the analysis after the results, neither touching a criterion: the
truncation record is matched by the nearest 2 − omega (block Q had used omega rounded to four decimals), and N* is not
printed where the fitted exponent of the truncation error is negative.

| criterion | registered | result | verdict |
|---|---|---|---|
| S1 | SR store, BGK, correction every 1 and 256 steps: theta ratio ≤ 0.3 at 4/4 | 0.043, 0.047, 0.074, 0.061 | pass |
| S2 | SR store, increment-form MRT, every step: ≤ 0.3 at 2/2 | 0.035, 0.062 | pass |
| S3 | RtN store, BGK, every 1 and 256 steps (added by RtN): ≤ 0.5 at 4/4 | 0.024, 0.049, 0.074, 0.086 | pass |
| S4 | every step: rms dJ_y ≤ 0.2 × uncorrected at 6/6 | 0.001–0.009 | pass |
| S5 | mean dA within 3 se; rms dM ≤ 2 × | \|z\| ≤ 1.4; 0.86–1.60 | pass |
| F_S | SR store, BGK, every step: ratio > 0.6 | 0.043, 0.074 | not fired |
| T1 | N × N, RtN store: mean dA in [−0.10, +0.05] at 4/4 for BGK, irb, TRT | BF16 −0.014 to −0.023; FP16 −0.0003 to +0.0001 | pass |
| T2 | N × N, BGK, RtN store: decay rate over 2–3 decay times in [0.7, 1.3] at 3/3 | 1.02, 1.02, 1.00 | pass |
| T3 | N × N, BGK: theta_rms RtN store / SR store ≤ 1 at 4/4 | 0.92, 0.72, 0.46, 0.79 | pass |
| T4 | N × N, RtN store: irb / BGK and TRT / BGK in [0.5, 2] | irb 0.78–1.49; TRT 0.82–1.45 | pass |
| T5 | 1 × N_y: all-16-bit RtN BGK stalled (mean dA ≥ +0.3) at chi = 0.03 in both formats | BF16 +2.34; FP16 −0.88 | **fail** (FP16) |
| T6 | 1 × N_y: FP32 arithmetic with the RtN store not stalled wherever the reference is, for BGK, irb, TRT | BGK and irb −0.002 to +0.029; TRT +1.70, +1.70, +0.19, +0.07 | **fail** (TRT) |
| T7 | 1 × N_y, BGK, RtN store: decay rate over 2–3 decay times in [0.7, 1.3] | 0.73, 1.00, 1.00, 1.00 | pass |
| B1 | no cross-flow, five v13 N × N conditions: R ≥ 1 for FP32 with the SR store at ≥ 4/5 | 2.3, 6.3, 7.2, 52, 6.0 | pass |
| B2 | "map irrelevant": R < 1 at ≥ 4/5 for both FP32 configurations | SR store as B1; RtN store 3.7, 6.0, 6.8, 37, 2.5 | not the case |
| B2 | the same with a cross-flow U0y = 0.02, 0.08 (BF16 38 × 38, U = 0.08) | SR store 18, 12.5; RtN store 146, 221 | not the case |

**S.** The correction with the exact total momentum works with FP32 arithmetic as it did in all-16-bit arithmetic:
theta_rms falls from 0.082 and 0.029 rad to 0.0018–0.0039 (ratio 0.024–0.086) with either store, at an interval of 1 or
256 steps, and for increment-form MRT as for BGK. Amplitude and mass are unchanged. With the RtN store the amplitude
bias (below) remains: the correction removes the phase error, not the bias.

**T, N × N.** With 32 replicas the RtN store does not stall the wave for any of the three collisions, and the decay
rate over the second to third decay time is 1.00–1.02 of the companion's. It has an amplitude bias: mean dA = −1.4 to
−2.3 % at one decay time in BF16, growing to −4.5 % at two and −6.0 % at three (the wave decays about 2 % too fast per
decay time), −0.03 % in FP16 (−0.10 % at three). Its phase error is 0.46–0.92 of the SR store's (the 0.37–0.72 of
block P came from 4–8 replicas; at 24 × 24 it is 0.92, not 0.50). The collision form changes theta by at most a factor
1.5.

**T, 1 × N_y** (U = 0.01, omega ≈ 1.9, chi = 0.03, 0.1, 0.3). All-16-bit RtN BGK is stalled in BF16 at all three chi
(mean dA +1.0 to +2.3 at one decay time) and in FP16 at chi = 0.3 (+0.62); in FP16 at chi = 0.03 and 0.1 the wave is not
stalled by the registered measure but is wrong (dA −0.88 and −0.20 at one decay time, +3.9 and +4.9 at three), so T5
fails as worded. With FP32 arithmetic and the RtN store, BGK and increment-form MRT are not stalled at any of the six
lattices (mean dA −0.2 to +2.9 % at one decay time); at BF16 1 × 54 (chi = 0.03) BGK drifts later (+12 % at two decay
times, +47 % at three, decay rate 0.73). **TRT at Lambda = 1/4 with the RtN store is stalled on 1 × N_y**: dA = +1.70
(the wave does not decay at all) at BF16 chi = 0.03 and 0.1 and FP16 chi = 0.03, +0.69 at FP16 chi = 0.1, +0.19 and +0.07
at chi = 0.3. On N × N the same arm is not stalled (T1). So "stagnation belongs to rounding inside the update" holds for
BGK and increment-form MRT on the lattices tested, not for TRT at Lambda = 1/4 on 1 × N_y; why TRT differs was not
examined.

**B, truncation.** Without cross-flow the error of the scheme against the Navier–Stokes solution at one decay time is
a modulus error of −6.6 / N_y² (1.14 %, 0.46 %, 0.15 % at N_y = 24, 38, 66; exponent 2.00), the same at 2 − omega =
0.02, 0.05, 0.1 and at U = 0.02, 0.08, with no phase error. A cross-flow adds a modulus error of about +3 U0y² that
does not fall with N_y (1.5–1.9 % at U0y = 0.08 for N_y ≥ 38) and a phase error of 0.003 rad at 38 × 38.

**B, round-off against truncation, no cross-flow.** R = e_ro / e_tr with e = sqrt(theta_rms² + rms(dA)²):

| configuration | BF16 24 × 24, U 0.08 | BF16 38 × 38, U 0.08 | BF16 38 × 38, U 0.02 | BF16 66 × 66, U 0.08 | FP16 38 × 38, U 0.08 | FP16 66 × 66, U 0.08 |
|---|---|---|---|---|---|---|
| all-16-bit SR, BGK | 45 | 35 | 12.5 | 182 | | 25 |
| all-16-bit SR, increment-form MRT | 7.4 | 7.5 | 2.1 | 39 | | 5.3 |
| FP32, SR store, BGK | 7.2 | 6.3 | 2.3 | 52 | 0.88 | 6.0 |
| FP32, RtN store, BGK | 6.8 | 6.0 | 3.7 | 37 | 0.70 | 2.5 |
| FP32, SR store, BGK, correction every step | 0.54 | 0.76 | | | | |
| FP32, RtN store, BGK, correction every step | 1.65 | 3.9 | | | | |
| all-16-bit SR, projected, correction every step | 0.63 | 0.95 | | | | |

(66 × 66 and the all-16-bit rows: 16 replicas, or 4 for the RtN store, from blocks P and v13.) In BF16 every
uncorrected configuration has a round-off error above the truncation error at every condition tested, by 2–50 with
FP32 arithmetic; in FP16 the two are equal near N = 38 (R 0.7–0.9 at 38 × 38, 2.5–6 at 66 × 66). With the correction
and the SR store the round-off error is below the truncation error (0.54, 0.76). With the correction and the RtN store
it is not (1.65, 3.9): what is left is the amplitude bias of the RtN store. By the scalings e_ro ∝ N and e_tr ∝ N^−2
the uncorrected SR configurations cross R = 1 at N* ≈ 12–31 in BF16 (FP32 arithmetic or increment collision; 7–16 for
all-16-bit BGK) and N* ≈ 36–40 in FP16; these are extrapolations, not measurements. At fixed N the crossing in
2 − omega (e_ro ∝ nu^(−3/2), e_tr independent of omega) lies at 0.07–0.08 for BF16 24 × 24 and 38 × 38 at U = 0.02 and
above 0.1 elsewhere.

**B, with a uniform cross-flow** (BF16 38 × 38, U = 0.08, 2 − omega 0.0501; theta: mean ± sd over replicas at one decay
time):

| configuration | U0y = 0: theta_rms | U0y = 0.02: theta | U0y = 0.08: theta | rms dJ_y (eps) at 0.02, 0.08 | R at 0.02, 0.08 |
|---|---|---|---|---|---|
| all-16-bit SR, BGK | 0.157 | +0.07 ± 0.30 | −0.38 ± 1.72 | 5587, 27401 | 94, 117 |
| all-16-bit SR, increment-form MRT | 0.034 | −0.008 ± 0.057 | −0.065 ± 0.188 | 832, 3255 | 17, 13 |
| FP32, SR store, BGK | 0.029 | +0.021 ± 0.057 | −0.029 ± 0.187 | 921, 3285 | 18, 12.5 |
| FP32, RtN store, BGK | 0.021 | **−0.49 ± 0.02** | **−3.34 ± 0.08** | 6325, 42909 | 146, 221 |
| FP32, SR store, BGK, correction every step | 0.0021 | +0.001 ± 0.003 | +0.005 ± 0.020 | 1.2, 5.0 | 1.3, 1.4 |

With a mean flow across the wave the SR walk is 2 and 6.5 times larger than at rest (as the single-step block D of v13
indicated), still zero-mean, and the correction removes it (theta 0.003 and 0.020 rad, R 1.3–1.4). The RtN store
behaves differently in kind: the total cross-momentum drifts systematically (the same in every replica: 6.3e3 and
4.3e4 eps, 7 and 13 times the SR walk), and the wave is displaced by −0.49 and −3.34 rad with a scatter of only 0.02
and 0.08. The RtN store is biased as soon as the stored populations carry a mean flow. The correction was not run with
the RtN store and a cross-flow.

Core-hours: 11.2 (run seconds), against 16.7 estimated.

## U — a uniform mean flow: the RtN store is biased, the SR store is zero-mean

Records `results/v14U_runs.jsonl.gz` (64 runs, salt `hw14U`) and `results/v14U_trunc.jsonl.gz` (15 fp64 runs), analysis
`scripts/v14_highomega.py analyse-U` → `results/v14U.md`, `results/v14U.json`; registration prereg §9 (1c14717, before any
run; the analysis was committed before the registration). Flow: the decaying shear wave with a uniform mean flow,
u_x = U sin(k y) + U0x, u_y = U0y, k = 2π/N_y, U = 0.08, on BF16 38 × 38 and FP16 38 × 38 (2 − omega 0.0501) and
BF16 24 × 24 (0.0203); mean flows (U0x, U0y) = (0, 0), (0, 0.02), (0, 0.08), (0.02, 0), (0.08, 0); one decay time; 32
replicas (RtN: the wave shifted by r/32 of a lattice spacing per replica, plus the dither). FP32 arithmetic with one
16-bit store unless stated. No non-finite replica. The analysis was not changed after the results.

| criterion | registered | result | verdict |
|---|---|---|---|
| U1 | BF16 38 × 38, RtN store, U0y = 0.02, 0.08: common negative drift of theta, ≥ 0.2 and ≥ 1.0 rad | −0.494 ± 0.034, −3.34 ± 0.07 | pass (block B: −0.49, −3.34) |
| U2 | FP16 38 × 38 and BF16 24 × 24: common negative drift at 4/4, and \|mean\| ≥ 2 × SR theta_rms at 4/4 | FP16 −0.0091, −0.0325 (SR rms 0.0073, 0.0274); BF16 24 × 24 −0.94, −5.65 (0.128, 0.441); drift 4/4, ≥ 2 × at 2/4 | **fail** (FP16: 1.2 × the SR rms) |
| U3 | RtN store: momentum along the flow lost with a common drift at 12/12 | negative at 12/12; a common drift at 10/12 (not at FP16 with U0x: −733 ± 1060, −2050 ± 2500 eps) | **fail** |
| U4 | loss at 0.08 / loss at 0.02 in [2, 16] at 6/6 | 6.6, 3.7, 2.9, 2.8, 6.1, 3.4 | pass |
| U5 | 38 × 38, FP16 / BF16: mean dJ_y (eps) in [1/4, 4]; mean theta in [1/32, 1/2] | dJ_y 0.17, 0.074; theta 0.018, 0.0097 | **fail** (FP16 loses far less) |
| U6 | flow along x: \|mean theta\| ≤ SR theta_rms at 6/6 | 0.0001–0.022 against 0.004–0.22 | pass |
| U7 | RtN store with the correction, U0y = 0.08: \|mean theta\| ≤ 0.5 × uncorrected at 3/3 | ratio 0.004, 0.047, 0.003; no common drift left | pass |
| U8 | SR arms zero-mean in theta, dJ_x, dJ_y: ≥ 95 % within 3 se, none beyond 5 se | 81/81 within 3 se; max \|z\| 2.4 | pass |
| U9 | SR store with the correction: theta_rms ≤ 0.3 × uncorrected at 6/6 | 0.077–0.132 | pass |
| U10 (i) | BF16 uncorrected, SR and RtN store: R ≥ 1 at 20/20 | 5.1–480 | pass |
| U10 (ii) | SR store with the correction: R ≤ 3 at 9/9 | BF16 38 × 38: 0.90, 1.29, 2.74; FP16: 0.10, 0.16, 0.28; BF16 24 × 24: 0.57, 3.98, 2.02 | **fail** (8/9) |
| U10 (iii) | U0y ≠ 0: R of the RtN store > R of the SR store at 6/6 | 148 > 14; 221 > 15; 3.1 > 2.2; 2.4 > 1.8; 92 > 12.5; 480 > 38 | pass |
| U11 | increment-form MRT within [0.5, 2] of BGK | SR theta_rms 0.79, 1.16; RtN loss 1.00, 1.03 | pass |
| F_U | U1 fails, or U2 holds at < 2/4, or U8 fails | U2 holds at 2/4 | not fired |

**The RtN store with a mean flow.** With a flow across the wave the RtN store loses cross-momentum in every replica
and the wave lags: BF16 38 × 38 −0.49 and −3.34 rad (dJ_y −6.5e3, −4.3e4 eps), BF16 24 × 24 −0.94 and −5.65 rad, with
a spread of 0.03–0.2 rad, against a zero-mean 0.05–0.44 rad for the SR store. Increment-form MRT gives the same
(−3.32 rad), TRT at Lambda = 1/4 −2.41 rad. In FP16 the lag is there but small: −0.009 and −0.033 rad, 1.2 times the
SR spread, and 55–100 times smaller than in BF16, not the 8 times that a loss proportional to the spacing would give
(U5 fails; the ratio is close to the square of the spacing ratio, 1/64). With a flow along x the RtN store loses
J_x (BF16: −5.2e3, −1.9e4, −2.4e3, −8.3e3 eps) and the wave is not displaced (U6).

**The registered mechanism.** Its predictions (a) momentum is lost, never gained, (b) a flow along x does not
displace the wave, and (d) restoring the total momentum removes the lag, hold. (c), a loss of the same order in eps
in both formats, is false: the bias falls much faster than the spacing. The mechanism as written (a biased rounding
of sub-spacing advective changes) is therefore not established; what is established is the loss and its direction.

**The correction is not a remedy for the RtN store in BF16.** It removes the lag (theta −0.013 ± 0.019, −0.016 ±
0.032 rad), but the amplitude then falls by 16–17 % with a flow of 0.08 across the wave and by 6–7 % along x (mean dA
−0.16, −0.17, −0.057, −0.066; without the correction −0.6 to −1.5 %), and the total momentum is still not held (dJ
−1.5e3, −5.4e2 eps with the correction every step). R stays at 6–15. In FP16 the same arm is harmless (dA −0.09 %,
R 0.25–0.26). This was not predicted.

**The SR store.** Zero-mean in theta, dJ_x and dJ_y in all 27 arms (81 of 81 within 3 standard errors). Its walk
grows with the mean flow: theta_rms 0.037 → 0.048, 0.23 (across, 0.02 and 0.08) and 0.031, 0.060 (along x) on BF16
38 × 38; 0.086 → 0.13, 0.44 and 0.10, 0.22 on BF16 24 × 24; 0.0046 → 0.0073, 0.027 and 0.0045, 0.0087 in FP16. The
correction cuts it to 0.08–0.13 of that (0.019 and 0.008 rad on BF16 38 × 38, 0.046 and 0.017 on 24 × 24, 0.0024 and
0.0007 in FP16) and leaves the amplitude alone.

**R** (round-off over truncation, as defined in prereg §9), FP32 arithmetic:

| lattice | store | (0, 0) | (0, 0.02) | (0, 0.08) | (0.02, 0) | (0.08, 0) |
|---|---|---|---|---|---|---|
| BF16 38 × 38 | SR | 8.1 | 14 | 15 | 6.8 | 13 |
| BF16 38 × 38 | RtN | 5.7 | 148 | 221 | 7.3 | 11 |
| BF16 38 × 38 | SR, correction | 0.90 | | 1.29 | | 2.74 |
| BF16 38 × 38 | RtN, correction | 4.1 | | 10.6 | | 13.1 |
| BF16 24 × 24 | SR | 7.5 | 12.5 | 38 | 8.9 | 19 |
| BF16 24 × 24 | RtN | 5.1 | 92 | 480 | 6.8 | 11 |
| BF16 24 × 24 | SR, correction | 0.57 | | 3.98 | | 2.02 |
| BF16 24 × 24 | RtN, correction | 1.7 | | 14.7 | | 6.3 |
| FP16 38 × 38 | SR | 1.02 | 2.2 | 1.8 | 0.99 | 1.9 |
| FP16 38 × 38 | RtN | 0.70 | 3.1 | 2.4 | 0.63 | 1.7 |
| FP16 38 × 38 | SR, correction | 0.10 | | 0.16 | | 0.28 |
| FP16 38 × 38 | RtN, correction | 0.10 | | 0.25 | | 0.26 |

All-16-bit SR BGK with a mean flow of 0.08: R 140 and 102 (BF16 38 × 38, across and along), 451 and 131 (BF16
24 × 24), 18 and 9.7 (FP16); all-16-bit SR increment-form MRT on BF16 38 × 38: 11.5 and 14.5, as the SR store. The SR
store with the correction is the only BF16 configuration near the truncation error with a mean flow (R 1.3–4.0 at
0.08), and it misses the registered bound of 3 at BF16 24 × 24 with the flow across the wave (3.98). The relative
energy of the whole velocity difference of that configuration is 0.06–0.12 at a mean flow of 0.08 in BF16 (0.02–0.03
at rest): it holds the error outside the wave's wavenumber, which R does not count.

Incidental, not pursued: with a mean flow of 0.08 along x, all-16-bit SR BGK loses 15 % (38 × 38) and 42 % (24 × 24) of
the amplitude. Core-hours: 12.5 (run seconds), against 18.1 estimated.

## V — all-16-bit arithmetic against the control

Records `results/v14V_runs.jsonl.gz` (56 runs, salt `hw14V`), `results/v14V_kicks.jsonl.gz` (9 single-step runs),
`results/v14V_trunc.jsonl.gz` (4 fp64 runs); analysis `scripts/v14_highomega.py analyse-V` → `results/v14V.md`,
`results/v14V.json`; registration prereg §10 (ddd0229, before any production run; the analysis was committed before the
registration). One change of the analysis after the results, not touching a criterion: a lookup compared the
rounding label in two spellings and found no record. Flow: the decaying shear wave with a uniform mean flow,
u_x = U sin(k y) + U0x, u_y = U0y, k = 2π/N_y, one decay time. Parts a–c: BF16 38 × 38 and FP16 38 × 38 (2 − omega
0.0501), BF16 24 × 24 (0.0203), U = 0.08, mean flows (0, 0), (0, 0.02), (0, 0.08), (0.02, 0), (0.08, 0), 32 replicas.
"Control" = FP32 arithmetic with the SR store, BGK (block U at the same condition). No non-finite replica.

### a — all-16-bit RtN with increment-form MRT: registered outcome (i), carried by BF16

| | biased (A stalled / B amplitude / C momentum / D phase) | indistinguishable from SR |
|---|---|---|
| BF16 38 × 38, 5 mean flows | 5 of 5 | 0 |
| BF16 24 × 24, 5 mean flows | 5 of 5 | 0 |
| FP16 38 × 38, 5 mean flows | 0 of 5 | 5 of 5 (e_ro RtN / SR 0.56–1.57) |
| with a mean flow / at rest | 8 of 12 / 2 of 3 | 4 of 12 / 1 of 3 |

Registered rule: (i) "SR is necessary in all-16-bit arithmetic for any collision" if biased at ≥ 8 of the 12
conditions with a mean flow: **met (8 of 12), outcome (i)**. It is met by BF16 alone (10 of 10) and exactly at the
threshold; in FP16 the RtN run is indistinguishable from SR at all five conditions. The prediction (BF16 10 of 10,
FP16 fewer than half, no stagnation) held. Nothing stalls (A at 0 of 15).

What the bias is, in BF16 (mean ± sd over the replicas):

- at rest: the amplitude is low by −2.2 % (38 × 38) and −1.6 % (24 × 24), sd 0.2–0.4 %; no phase error beyond the
  SR spread (e_ro RtN / SR 0.63, 0.73);
- flow across the wave: momentum lost (dJ_y −1.1e4, −6.4e4 eps on 38 × 38; −5.6e3, −2.6e4 on 24 × 24) and the wave
  lags by −0.76 ± 0.04 and −4.0 ± 0.08 rad (38 × 38), −1.35 ± 0.10 and −5.7 ± 0.25 rad (24 × 24), against a zero-mean
  0.06–0.35 rad under SR: e_ro 10–26 times the SR run's;
- flow along x: J_x lost (−7.0e3, −2.6e4, −3.3e3, −1.2e4 eps), no displacement of the wave.

These are the same signs and sizes as the RtN store of the control (block U: −0.49, −3.34, −0.94, −5.65 rad), a
little larger. In FP16: lag −0.010 ± 0.005 and −0.028 ± 0.015 rad, amplitude −0.04 %, none beyond twice the SR rms.
The reference, all-16-bit RtN BGK, destroys the wave: at rest e_ro 1.6–3.3 (BF16) and R 106–787; with a mean flow of
0.08 the amplitude is gone in BF16 (dA −0.95 to −0.99).

### b, c, d

| criterion | registered | result | verdict |
|---|---|---|---|
| Vb1 | all-16-bit SR irb / control: theta_rms and sd of dA in [0.7, 1.4] at ≥ 13/15 each | theta 0.67–1.44 (13/15; outside: 0.67 at BF16 38 × 38 (0, 0.08), 1.44 at (0.08, 0)); dA 0.83–1.56 (14/15) | pass |
| Vb2 | zero-mean in theta, dJ_x, dJ_y: ≥ 95 % within 3 se, none beyond 5 se | 72/72; max \|z\| 2.9 | pass |
| Vb3 | correction: theta_rms ≤ 0.3 × uncorrected at 9/9; mean dA within 3 se | 0.043–0.152; \|z\| ≤ 1.3 | pass |
| Vb4 | corrected all-16-bit / corrected control, e_ro in [0.5, 2] at 9/9 | 0.71–1.35 | pass |
| Vc1 | single step, all-16-bit irb / control: kappa and D in [0.7, 1.4] at ≥ 10/12 each | kappa 0.91–1.29 (12/12); D 0.92–1.21 (12/12) | pass |
| Vc2 | expectation: all-16-bit BGK / control ≥ 5 | kappa 64–116; D 12.7–17.1 | as expected |
| Vd1 | 2 − omega = 0.0020, theta_rms all-16-bit irb / control: general if ≥ 1.3 at ≥ 3/4; not general if in [0.7, 1.3] at ≥ 3/4 | 0.85, 0.98, 0.95, 1.31 | **not general** (prediction failed) |

**b.** All-16-bit SR with increment-form MRT has the accuracy of the control at rest and with a mean flow, in the
phase (0.67–1.44, median 1.04) and in the amplitude spread, and it is zero-mean. The correction with the exact total
momentum works in all-16-bit arithmetic with a mean flow and in FP16: theta_rms falls to 0.04–0.15, to the level of
the corrected control (0.71–1.35). R with the correction, all-16-bit / control:

| lattice | at rest | 0.08 across the wave | 0.08 along x |
|---|---|---|---|
| BF16 38 × 38 | 1.10 / 0.90 | 1.55 / 1.29 | 2.60 / 2.74 |
| BF16 24 × 24 | 0.67 / 0.57 | 2.83 / 3.98 | 2.22 / 2.02 |
| FP16 38 × 38 | 0.13 / 0.10 | 0.17 / 0.16 | 0.33 / 0.28 |

Without the correction R of all-16-bit SR irb is 8–30 in BF16 and 1.1–2.2 in FP16. Incidental, no criterion: on BF16
24 × 24 the all-16-bit SR irb amplitude is low on average by −0.4 % at rest and −1.4 %, −1.9 % with a mean flow of
0.08 (sd 0.6–1.8 %); the control has −0.1 %, −0.3 %, −0.6 % there.

**c.** One SR step of all-16-bit irb has the kick variances of the control: kappa 0.12–0.16 against 0.11–0.16, D at
the store floor in both (0.92–1.21 of the control). All-16-bit BGK has 64–116 times the kappa and 12.7–17.1 times the
D of the control, on N × N at U = 0.08 as on v13's 1 × N_y lattices (51–92; 11–16).

**d.** At 2 − omega = 0.0020 the all-16-bit increment collision is not generally behind the control: 0.85 (FP16
24 × 24, U = 0.005), 0.98 and 0.95 (FP16 16 × 16, U = 0.005, 0.0025), 1.31 (BF16 16 × 16, U = 0.005). Block P's 1.51
(FP16 24 × 24, U = 0.01, 16 replicas) is the largest of five; the gap is not a property of the viscosity. R there:
0.34–1.45 (FP16), 5.8 (BF16).

Core-hours: 11.1 (run seconds), against 21.5 estimated.

## W — TRT with the odd rate stored as the small number

Registration: `notes/v14-highomega-prereg.md` §11 (22af57c); analysis `analyse_W` committed before it (08ac5ba) and
run unchanged; records `results/v14W_runs.jsonl.gz` (26 runs), `v14W_single.jsonl.gz` (40), `v14W_stab.jsonl.gz` (24);
tables `results/v14W.md`; 5.93 core-h (estimated 8.0, budget 10). "old": odd constant fl(omega), relaxed as
fl(fl(sigma_m g) − g); "new": odd rate fl(2 − omega), relaxed as fl(g − fl(som g)), Lambda = 1/4 exactly for the
effective omega (`results/v14W_consts.md`).

| | criterion | result | verdict |
|---|---|---|---|
| Wa1 | one SR step, 1 × 32, new / old in [0.7, 1.4] at ≥ 9/10: mass, J_y, kappa | 10/10 each; mass 0.97–1.04, J_y 0.93–1.03, kappa 0.90–1.06 | pass |
| Wa2 | new form, omega ≥ 1.9: mass change within [0.7, 1.4] of BGK's at 6/6 | 0.97–1.01 | pass |
| Wb1 | theta_rms new / old in [0.7, 1.4] at 3/3, fully 16-bit and control | 0.89, 0.77, 1.16; 1.05, 0.98, 0.97 | pass |
| Wb2 | new form: fully 16-bit theta / floor ≥ 1.5 at 24 × 24; control theta / floor in [0.7, 1.4] at 3/3 | 2.11 (38 × 38: 0.98, 0.86); 1.24, 1.08, 0.94 | pass, pass |
| Wc1 | new form, RtN store, N × N: mean dA in [−0.10, +0.05] at 4/4 | −0.023, −0.016, −0.013 (BF16), +0.00001 (FP16) | pass |
| Wc2 | new form, RtN store, 1 × N_y: stalled at the same four lattices as the old form | 4/6 and 4/6; dA +1.70, +1.70, +0.18 (BF16), +1.72, +0.63, +0.07 (FP16) | pass |
| Wd1 | mean flow 0.08 across the wave: RtN-store lag and SR-store theta_rms, new / old in [0.7, 1.4] | −2.39 against −2.41 rad (0.99); 0.167 against 0.181 rad (0.92) | pass |
| We1 | fp64, 2 − omega = 0.002: new form stable at 4/4; old form with BF16 constants unstable at ≥ 1 of 2 | new 4/4; old BF16 0/2 stable (non-finite within 6 flow-through times) | pass |
| We2 | fully 16-bit SR, FP16 16 × 16, 2 − omega = 0.002: theta_rms new / old in [0.7, 1.4], no non-finite | 0.80 (0.0446 against 0.0555 rad); 0 | pass |

**What it shows.** At 2 − omega ≥ 0.02 the two forms cannot be told apart: one SR step, the phase error over a decay
time in either arithmetic, the bias and the stall with the RtN store and the lag with a mean flow all agree within the
registered bands; the largest shifts (J_y 0.93, kappa 0.90) are at BF16 omega = 1.98, where the old odd rate was 17 %
off. No statement of v14 about TRT was an artefact of the constant.

**One SR step of the new form (1 × 32, U = 0.01, omega ≥ 1.9).** Momentum change 0.13–0.33 eps along the wave velocity
and 0.042–0.090 eps across it: 0.03–0.19 of BGK's and 0.34–0.90 of the increment-form MRT collision's. Mass change
1.50–1.57 eps, BGK 1.50–1.57, increment-form MRT 0.36–0.38. The odd part, which carries the momentum, is relaxed at the
small rate omega_-, the even part, which carries the mass, at omega.

**Against the store floor (BF16, v13's floor of the TRT state).** Control 0.94–1.24; fully 16-bit 0.86–2.11, the 2.11
at 24 × 24 (v13, old form: 2.2).

**Near omega = 2.** In double precision at 2 − omega = 0.002 the old form with BF16 constants (fl(omega) = 2, no odd
relaxation) goes non-finite within 6 flow-through times at U = 0.005 and 0.01; the new form is stable over 30, with an
x-dependent energy of 8e-7 and 2.6e-3 of the wave (BGK 1e-7, 3e-7). With FP16 constants (odd rate off by −2.3 % in the
old form) both forms are stable. By the registered rule the instability of TRT with BF16 constants at 2 − omega = 0.002
found in the probes (`results/v14hw_prelim.md`, prereg §1) was an artefact of the constant. At 2 − omega = 0.0002
every arm goes non-finite: BGK within 6 flow-through times, old TRT 9–12, new TRT 12–15 (reported, no prediction).

**Not remeasured, and what follows for the manuscript.** Block W has no 1 × N_y run over a decay time under SR and did
not sample D of the new form on N × N. The manuscript therefore states TRT's write-back from single steps (not "40–200
times below BGK over a decay time"), counts the walk law on N × N for the increment collisions only (9 of 10), shows TRT
in Fig. 1(a) only and no TRT point in Fig. 2. The old-form rows of the increment collisions (rates `l4`) and the
old-form TRT replicas of v13's first walk test were taken out of the ranges and of Fig. 2(a)
(`notes/registrations.md`).
