# v14 (preliminary): 16-bit round-off at relaxation rates close to 2 — registration

Written and committed before any run of the designs registered here (blocks R and Q). The probes in §1 ran before this file
and are not part of any design: they are what the design had to be changed for. Code `scripts/v14_highomega.py` (kernel
`v13_square._sq` unchanged; runner `HWLat`/`work14`; laws `var_theta_series`, `noise_series`; probes `stab64`,
`colprobe`; blocks P/Q/R), tests `tests/test_v14_laws.py`. Host B, CPU only, private tsp queue, `nice -n 19`,
8 workers. The parameter is 2 − omega throughout (omega is not representable in 16 bits at these values).

## 0. Status of the blocks

| block | question | status |
|---|---|---|
| §1 probes | is the shear wave at 2 − omega ≤ 2e-3 measurable over 10–100 flow-through times at all? | done, results committed (`results/v14hw_prelim.md`) |
| main design (accuracy per flow-through, four collisions, SR/RtN/RZ, FP32, mean flow, perturbation) | as briefed | **not registered, not run** (§5): §1 shows that the companion itself is unstable on N × N lattices at 2 − omega ≤ 2e-4 and 16-bit columns blow up; the stability design drafted for option 1 was not run, by decision 2026-11-16 |
| P (16-bit store, 32-bit arithmetic) | v13 square cells and one 2e-3 cell where fp64 BGK is stable | **registered here (§7)**, after the decision of 2026-11-16 |
| Q (realizable momentum correction) | v13 square cells (2 − omega 2e-2, 5e-2) | **registered here (§3)**; its 2e-4 / 2e-6 cells not run (decision 2026-11-16) |
| R (D along the SR trajectory) | v13 square cells and three N_x = 1 cells | **registered here (§2)** |
| S, T, B (the correction with FP32 arithmetic; the RtN store; round-off against truncation error) | v13 N × N conditions, 1 × N_y at omega ≈ 1.9, an fp64 scan | **registered here (§8)** |
| U (a uniform mean flow: bias of the RtN store, SR zero-mean, the correction) | 38 × 38 (BF16, FP16), 24 × 24 (BF16); flows across the wave and along x | **registered here (§9)** |
| V (all-16-bit arithmetic against the control: RtN with the increment collision; SR with the correction; single-step variances; 2 − omega = 0.0020) | the lattices and mean flows of U; four conditions at 2 − omega = 0.0020 | **registered here (§10)** |
| W (TRT at Lambda = 1/4 with the odd rate stored as the small number, against the form run so far) | 1 × 32 single steps; three N × N lattices; the RtN-store conditions of T; one mean flow; 2 − omega ≤ 0.002 | **registered here (§11)**; run, nine criteria passed (`results/v14W.md`, `notes/v14-highomega.md` section W) |

## 1. What the probes found (before any design)

Records: `results/v14hw_smoke.jsonl.gz` (80 runs), `results/v14hw_stab.jsonl.gz` (360 fp64 runs),
`results/v14hw_colprobe.jsonl.gz` (45 runs); tables `results/v14hw_prelim.md` (`v14_highomega.py prelim`);
representation `results/v14hw_consts.jsonl` (`consts`).

1. **Smoke** (N = 16 squares, U = 0.08, 20 T_a, BF16 and FP16, four collisions, SR and RtN, salt `hw14smoke`; it used the
   first brief's series ending at 1e-6). At 2 − omega = 2e-2 all 16 runs are finite after 20 T_a. At 2 − omega ≤ 2e-3
   every one of the 64 runs (every collision, both formats, both roundings) has non-finite replicas, the first at
   2.3–5.1 T_a, and was stopped by 6.2 T_a; the fp64 companions of BGK, projected and increment-form MRT (the same
   scheme in exact arithmetic) are by then off the wave (energy outside the wave mode 0.7–3.0 times the signal at 2e-3,
   0.06–1.8e3 at ≤ 2e-4, at the stop).
2. **The double-precision scheme alone** (N × N, N = 16, 24, 48; U = 0.01, 0.02, 0.04, 0.08; seeded by the dither of
   BF16 or FP16; BGK and TRT at Lambda = 1/4 with the rounded constants of that format; up to 100 T_a, 30 at U ≤ 0.02).
   - 2 − omega = 2e-2: stable in every case.
   - 2 − omega ≤ 2e-4: BGK unstable in every case (72/72): energy outside the wave mode grows by 7–22 e-folds per
     flow-through time (growth per step ∝ U/N), crosses 10 times its seed at 1.4–2.6 T_a and blows up at 2.9–4.7 T_a,
     with either seed amplitude (BF16 dither 1e-6, FP16 dither 2e-8 of the signal energy).
   - 2 − omega = 2e-3: BGK unstable at 16/24 (onset 1.4–3.7 T_a, blow-up 3.7–7.4); stable at U = 0.01 (all N) and at
     U = 0.02, N = 48.
   - TRT at Lambda = 1/4 grows more slowly (0.6–8.5 e-folds per T_a, blow-up 4.7–16.2 T_a at ≤ 2e-4, 72/72) and is
     unstable at 20/24 at 2e-3; stable only in FP16 at 2e-3 (omega_- = fl-rounded 0.00195 ≠ 0) for U ≤ 0.02. Its odd
     rate is exactly zero (sigma_- = fl(omega) = 2) in BF16 at every 2 − omega ≤ 2e-3 and in FP16 at ≤ 2e-4.
   - Started from the exact x-invariant state (no dither), nothing grows over 100 T_a at any 2 − omega (120/120, Eoth ≤
     7e-16): the instability needs an x-dependent seed, which fp64 round-off of an x-invariant state never supplies.
3. **N_x = 1 columns** (N_y = 24, U = 0.08, BF16). fp64 alone keeps the wave at every 2 − omega for 100 T_a (no 2D modes
   exist; TRT's energy outside the mode reaches 0.08–0.1 of the signal at ≤ 2e-5 without blowing up). In 16 bits the
   columns blow up anyway: BGK and increment-form MRT at 2 − omega ≤ 2e-4 under SR (8/8 replicas) and RtN (4–8/8), first
   non-finite at 13–16 T_a; TRT at Lambda = 1/4 at 2.6–3.1 T_a for every 2 − omega ≤ 2e-3; at 2e-3 BGK and MRT under SR
   survive 30 T_a (theta_rms 2.1 and 0.6 rad) while under RtN they go non-finite at 16–20 T_a. The energy outside the wave mode grows about linearly in time before the
   blow-up (undamped accumulation of round-off at vanishing viscosity), i.e. this one is round-off driven.

So **the high-omega regime cannot be assessed with this test flow over 10–100 flow-through times**: on N × N lattices the
scheme itself (double precision) is unstable within about 5 T_a at 2 − omega ≤ 2e-4 (≤ 2e-3 at U ≥ 0.04), for BGK and for
every collision that equals it in exact arithmetic, and TRT at Lambda = 1/4 does not escape; on columns, where the scheme is
stable, 16-bit round-off alone blows the flow up within about 15 T_a. This confirms the author's experience (plain BGK
diverges at these rates even in FP64) for a laminar single-mode wave, with a growth rate set by advection. The redesign is
the author's decision (§5).

**Representation** (`results/v14hw_consts.jsonl`; constants rounded once by RtN, used identically by the run and its
companion): sigma = fl(2 − omega) has a relative error ≤ 1.6e-3 in BF16 and ≤ 4e-4 in FP16 down to 2e-4; FP16 goes
subnormal at 2e-5 (+0.14 %) and 2e-6 (2.0266e-6, +1.3 %). sigma_- = fl(omega) of TRT at Lambda = 1/4 is exactly 2 (odd
rate omega_- = 0, no relaxation of the odd moments) in BF16 for every 2 − omega ≤ 2e-3 and in FP16 for ≤ 2e-4. In the
kernel the relaxation is fl(fl(sigma n) − n) (projected: − 2n): under RtN sigma n is lost whenever |sigma| is below half
the relative spacing (BF16 1.95e-3–3.9e-3, FP16 2.4e-4–4.9e-4), i.e. RtN computes omega = 2 exactly for 2 − omega ≤ 2e-4
in BF16 (partly at 2e-3) and ≤ 2e-4 in FP16; under SR it is kept in expectation. Counted in the analysis.

> **Added 2026-11-17, after block W.** What this section says about TRT at Lambda = 1/4 was obtained with the old
> form of the odd constant, sigma_- = fl(omega), which is exactly 2 at 2 − omega ≤ 0.002 in BF16 and at ≤ 0.0002 in
> FP16: there the odd part was not relaxed at all. By the artefact rule of §11 the behaviour of TRT with BF16
> constants at 2 − omega = 0.002 is an artefact of that constant: in double precision the old form goes non-finite
> within 6 flow-through times and the well-conditioned form is stable over 30 (We1, `results/v14W.md`). At
> 2 − omega = 0.0002 BGK and both forms go non-finite (the well-conditioned form latest, 12–15 flow-through times),
> so the statement that TRT does not escape the instability of the scheme there stands.

## 2. Block R — why the walk law is low for BGK (registered)

**Question.** On N_x = 1 and on squares the measured theta_rms of BGK is above the walk-law prediction at every point
(squares: 1.18–1.54, gm 1.33, `results/v13s.md`). Under SR the kicks are mean independent, so Var(sum) = sum of
E[conditional variance] along the SR trajectory exactly; an excess therefore means that D sampled from fp64 states rounded
once does not represent D along the 16-bit trajectory.

**Design** (`traj_specs`, `traj_one`, salt `hw14R`). The ten v13 square cells for std/bgk and proj/bgk (BF16 38 × 38 at
U = 0.02 and 0.08, 24 × 24, 66 × 66; FP16 66 × 66; omega as in v13, 8 replicas) and three N_x = 1 cells (BF16 N = 38,
omega 1.95, U = 0.08 and 0.02; FP16 N = 96, omega 1.98, U = 0.08; 32 replicas), std and proj. Each run steps the SR
trajectory and its fp64 companion to one decay time; at the seven v13 times (0–1 decay time) it samples, with 64 SR draws
per replica, (i) D_traj from the SR replicas' own states and (ii) D_once from the companion's states rounded once by SR;
pred_traj and pred_once are the walk law with each. The measured theta_rms of record is v13's (`results/v13s.md`,
16–32 replicas) for the squares and the 32-replica runs themselves for the columns.

**Predictions** (mine). D_traj exceeds D_once for BGK because the 16-bit state carries round-off in its non-equilibrium
part, which the rebuilt equilibrium's write-back acts on; the projected collision sits at the store floor, which depends
only on the stored magnitudes. Expected variance ratio W = pred_traj² / pred_once²: std ≈ 1.7 (the post hoc factor of
`notes/v13-drift.md`), proj ≈ 1.0.

**Criteria** (squares; the columns are reported and cut first).
- **R1.** std: W in [1.3, 2.3] at ≥ 4 of 5 cells; proj: W in [0.8, 1.25] at ≥ 4 of 5.
- **R2.** std: theta_rms(v13) / pred_traj in [0.8, 1.25] at ≥ 4 of 5 cells (the excess is explained); proj the same.
- **R3.** D_once against v13's frozen D (`results/v13s_pred.jsonl`, exact-start trajectory): pred_once / pred_v13 in
  [0.8, 1.25] at ≥ 8 of 10 runs (the two rounded-once rules agree; otherwise R1 is read against pred_v13).
- **F_R (refutes the explanation).** std W < 1.2 at ≥ 3 of 5 cells while theta_rms(v13) / pred_v13 ≥ 1.15 there.

## 3. Block Q — a realizable correction of the total momentum (registered, v13 cells)

**Question.** v13's intervention subtracted the drift of the total cross-momentum in exact arithmetic (a diagnostic). Can a
16-bit code do it? Every n steps the total momentum (x and y) is computed as an exact sum of the stored values, a double
scalar per component and replica (two scalars per run, affordable in any code), compared with its initial value, and the
defect is put back into the populations spread uniformly over the nodes with the equilibrium weights,
Delta G_i = fl16(K_i c_i · dj / 12) (mass-free before rounding), added to every stored population with SR or RtN.

**Design** (`q_specs`, salt `hw14Q`). BF16, U = 0.08, the v13 square cells 24 × 24 (omega 1.9797, 2 − omega 0.020) and
38 × 38 (omega 1.9499, 0.050); projected collision and BGK; arms: uncorrected, SR n = 1, 16, 256, RtN n = 1, 256; one decay
time; 32 replicas; 24 runs. Measures (`work14`): theta, k ∫ V dt, dJ_x, dJ_y, dM, the modulus error dA, Etot.

**Predictions** (mine). SR keeps the corrected totals at J0 up to the rounding noise of the correction itself, which
does not accumulate (each correction removes the previous one's noise), so the mean flow stops walking and theta falls to
the across-amplitude level (v13 T4a: 0.010–0.019 rad for proj on N_x = 1; std keeps 0.09–0.23 rad of non-walk error).
The correction per population is far below half an ulp of a typical stored population, so I first expected RtN to lose
it; the smoke (§4) showed otherwise (RtN n = 1 cut theta 7-fold for proj): with storage shifted to deviations from rest
many populations are small, their ulp is fine, and the correction survives there. Q3 is registered with that knowledge.

**Criteria** (ratio = theta_rms(arm) / theta_rms(uncorrected, same seeds), per cell and collision).
- **Q1.** SR n = 1 and 16: proj ratio ≤ 0.3 at both cells; std ratio ≤ 0.6 at both cells.
- **Q2.** SR n = 256: proj ratio ≤ 0.5 at both cells.
- **Q3.** RtN n = 1 and n = 256: ratio ≤ 0.5 for proj at both cells (the correction survives in the small populations),
  and RtN n = 1 at least 1.5 times SR n = 1 for proj (it survives only partly). The prior expectation "RtN loses it"
  (ratio in [0.8, 1.25]) is recorded as already falsified by the smoke.
- **Q4.** SR n = 1: rms dJ_y at one decay time ≤ 0.2 × uncorrected (both collisions, both cells).
- **Q5 (side effects).** Mean dA of each SR arm within 3 standard errors of the uncorrected arm; rms dM ≤ 2 × uncorrected.
- **F_Q.** SR n = 1 proj ratio > 0.6 at either cell: a realizable correction does not work in 16 bits.

## 4. Smoke of Q and R (13 × 13, chi 0.1, salt `qrsmoke`, not part of the design)

Record `results/v14_qrsmoke.txt`. BF16, omega for chi = 0.1 on 13 × 13, U = 0.08, 1950 steps (12 T_a), 16 replicas.

| collision | arm | theta_rms | rms dJ_y (eps) | rms dM (eps) | mean dA |
|---|---|---|---|---|---|
| proj | none | 0.0353 | 80.3 | 254 | −0.0036 |
| proj | SR n = 1 / 16 / 256 | 0.0044 / 0.0044 / 0.0042 | 0.36 / 5.2 / 15.4 | 243 / 237 / 191 | −0.003 / −0.001 / −0.001 |
| proj | RtN n = 1 | 0.0051 | 1.6 | 338 | −0.0013 |
| std | none | 0.197 | 436 | 1131 | −0.014 |
| std | SR n = 1 / 16 / 256 | 0.035 / 0.028 / 0.058 | 0.66 / 29.9 / 123 | 1201 / 1372 / 1129 | −0.015 / −0.024 / −0.012 |
| std | RtN n = 1 | 0.046 | 7.4 | 863 | −0.047 |

R smoke (8 replicas): std D_traj / D_once 1.12, 1.43, 1.55, 2.27, 2.10, 2.40, 2.76 at 0, 0.1, …, 1 decay time,
pred_traj / pred_once 1.26 (W 1.58), measured theta 0.45 against pred_traj 0.25 (8 replicas, sampling error ≈ 25 %);
proj D_traj / D_once 0.81–1.14, W 1.00, measured 0.057 against 0.056. The R1 band for std was set before this smoke
(1.3–2.3) and is kept.

## 5. Held for the author: the main design, P, the mean-flow and perturbation blocks

The briefed main design measures errors relative to the companion over 10–100 T_a. By §1 that is impossible at
2 − omega ≤ 2e-4 (the companion leaves the wave within about 5 T_a on squares; 16-bit columns blow up within about
15 T_a), and at 2e-3 possible only at U ≤ 0.02 on large squares. Options (my proposal first):

1. **Stability as the outcome, accuracy where it exists.** (a) Onset time and growth rate on squares for fp64, FP32 RtN,
   16-bit SR, RtN, RZ and the 16-bit store with FP32 arithmetic (block P), every 2 − omega, BGK, one increment
   collision and TRT, from the same seeds (does the rounding mode shift the onset or the growth rate?), plus RtN/RZ from
   an x-invariant start (deterministic rounding cannot seed 2D modes; SR does). (b) Accuracy per flow-through time where
   the companion is stable: squares at 2e-2 (100 T_a) and 2e-3 at U = 0.01; columns at every 2 − omega up to the 16-bit
   blow-up, with the walk law and the noise law (`noise_series`) predicting theta and the noise energy, and the noise law
   registered as a predictor of the blow-up time. (c) Mean flow U_0 = U at 2e-2 only. The perturbation probe is dropped
   (the dither already seeds the instability). Estimated ≲ 60 core-h with the ×3 margin.
2. Change the test: a collision that is stable at omega → 2 in exact arithmetic (regularized, entropic or cumulant), so
   that round-off can be separated from the scheme's own instability. A change of scope.
3. Report §1 as the v14 result and stop.

Decision 2026-11-16: stop the high-omega exploration; the stability design drafted for option 1 (never committed) is
not run, by decision 2026-11-16; block P is added, only where BGK is stable in fp64 (§7).

## 6. Cost

Rates from the smoke (contended host): 2.2–4.4 us per node-step-replica (SR + companion). Block R ≈ 4.2 core-h,
block Q ≈ 7 core-h (the n = 1 arms run one step per call; in the smoke they were as fast as the uncorrected arm); ×3:
34 core-h. Probes used so far: ≈ 2 core-h (smoke 80 runs, stability map 360 fp64 runs, column probe 45 runs, Q/R
smoke).
Cap 250 core-h for the whole of v14.

## 7. Block P — FP32 arithmetic, one store rounding to 16 bits (registered, v13 cells and one 2e-3 cell)

**Question.** A practical code computes the whole collide-stream update in FP32 and rounds the populations once to the
16-bit format on store. Does standard BGK's write-back penalty (v13: kick variance 11–16 times the store floor, theta
4.5–6.0 times that of the increment collisions on N × N) and the walk of the conserved mean flow survive in that
configuration, or do they collapse to the level of the increment collisions (the store floor)?

**Design** (`p_specs`, `p_one`, salt `hw14P`; one decay time, as v13). Flow: the decaying shear wave (unforced
Kolmogorov-type flow) u_x = U sin(k y), k = 2π/N_y, D2Q9, populations stored as 36 (f − w), every node dithered
independently, fp64 companion from the same initial state; omega and the 16-bit relaxation constant as in v13 (the
P arms and their companions use the same sigma, so only the arithmetic differs). P = every operation of the step in FP32
RtN, then every population rounded to the 16-bit format, by SR (P-SR) or RtN (P-RtN).

| N_x × N_y | k | U | 2 − omega | format | U k / (2 − omega) | arms (replicas) |
|---|---|---|---|---|---|---|
| 38 × 38 | 2π/38 | 0.02 | 0.0501 | BF16 | 0.07 | P-SR BGK (32), P-RtN BGK (8), P-SR irb (32), P-SR TRT Lambda = 1/4 (32) |
| 38 × 38 | 2π/38 | 0.08 | 0.0501 | BF16 | 0.26 | same |
| 24 × 24 | 2π/24 | 0.08 | 0.0203 | BF16 | 1.03 | same |
| 66 × 66 | 2π/66 | 0.08 | 0.0504 | BF16 | 0.15 | P-SR BGK (16), P-RtN BGK (4) |
| 66 × 66 | 2π/66 | 0.08 | 0.0504 | FP16 | 0.15 | P-SR BGK (16), P-RtN BGK (4) |
| 24 × 24 | 2π/24 | 0.01 | 0.0020 | FP16 | 1.31 | 16-bit SR BGK (16), 16-bit SR irb (16), P-SR BGK (16), P-RtN BGK (8) |

The first five rows are the N × N cells of `notes/v13-square.md`; the reference values are v13's measured 16-bit SR
runs there (`results/v13s.md`, `results/v13s_runs.jsonl.gz`): theta_rms of BGK 0.047, 0.153, 0.504, 0.272, 0.037 rad and of
irb 0.0089, 0.0337, 0.0846, 0.0590, 0.0080 (ratio 4.5–6.0); rms dJ_y at one decay time (eps) BGK 527, 2079, 1987,
6406, 6923 and irb 110, 420, 251, 1330, 1504 (ratio 4.6–7.9). The last row is the only 2 − omega = 2e-3 point: it is
below the fp64 stability boundary of `notes/v14-diagnosis.md` A (U k / (2 − omega) ≤ 1.96 stable), and since v13 has no
run there, its 16-bit SR references are run in the block. FP16 rather than BF16 there, because the BF16 walk at
U = 0.01 over one decay time would exceed one radian. Records per arm at 0, 0.1, …, 1 decay time: theta, the modulus
error dA = |A| / |A_fp64| − 1, dJ_x, dJ_y, dM (eps), non-finite replicas; for SR arms D_traj (the run's own states)
and D_once (the companion's states rounded once by SR), each with the arm's own step, 64 draws on 8 replicas, and the
walk law with each (pred_traj, pred_once) and with the store floor (pred_floor).

**Predictions** (mine). With FP32 arithmetic the rounding of the rebuilt equilibrium and of the relaxation is 2^16
(BF16) or 2^13 (FP16) times finer than in 16 bits, so what is left is the store, which is the same for every collision:
BGK's penalty is gone, at one step and over the run, and BGK, irb and TRT under P sit on the store floor. The smoke
(below) gave P-SR BGK D = 0.88–0.98 of the floor at one step (24 × 24, BF16, 2e-2, `results/v14_smoke2.txt`). Under P-RtN
the store rounding is deterministic and the per-step decrement of the wave (chi = 0.01–0.08 of the unit round-off) is
far below the 2D RtN stagnation threshold (K3: chi* ≥ 0.15), so the decay stalls as in all-16-bit RtN: FP32 arithmetic
does not rescue RtN.

**Criteria** (Π = theta_rms(P-SR BGK) / theta_rms(v13 16-bit SR irb), same cell; Π_J the same with rms dJ_y).
- **P1 (one step).** P-SR BGK D_once / store floor at t = 0 in [0.8, 1.25] at ≥ 4 of the 5 v13 cells.
- **P2 (over the run; the main criterion).** Penalty **gone**: Π in [0.7, 1.4] at ≥ 4 of 5 cells. Penalty **survives**:
  Π ≥ 2 at ≥ 3 of 5 cells (v13 BGK: 4.5–6.0). Anything else is reported as partial.
- **P3 (walk of the mean flow).** Π_J in [0.7, 1.4] at ≥ 4 of 5 cells (gone); Π_J ≥ 2 at ≥ 3 (survives; v13 BGK 4.6–7.9).
- **P4 (the law).** theta_rms(P-SR BGK) / pred_once in [0.8, 1.25] at ≥ 4 of 5 cells, and W_P = (pred_traj /
  pred_once)^2 in [0.8, 1.25] at ≥ 4 of 5 (D does not grow along the trajectory; 16-bit BGK in block R: 1.29–2.02).
- **P5 (collision form).** At the three cells where they run: theta_rms(P-SR irb) / theta_rms(P-SR BGK) in
  [0.7, 1.4] at 3 of 3; theta_rms(P-SR TRT) / v13's floor theta of TRT at that cell (`results/v13s.md`, the walk
  law with the store floor of the TRT state: 0.0083, 0.0361, 0.136) in [0.7, 1.4] at 3 of 3. That is, TRT loses its
  mass write-back (v13 at 24 × 24: 0.305, 2.2 times its floor) but keeps its own floor, which is higher than
  BGK's where its stored populations are larger (24 × 24: 0.136 against 0.086).
- **P6 (RtN store).** P-RtN BGK: mean dA at one decay time ≥ +0.3 at ≥ 4 of 5 v13 cells (the decay stalls), while
  P-SR BGK |mean dA| ≤ 0.05 at ≥ 4 of 5. theta and dJ_y of P-RtN are reported without a criterion.
- **P7 (the 2e-3 cell).** (a) 16-bit SR BGK / 16-bit SR irb theta_rms ≥ 3 (the penalty exists there); (b) theta_rms(P-SR
  BGK) / theta_rms(16-bit SR irb) in [0.7, 1.4]; (c) P-SR BGK theta_rms / pred_once in [0.8, 1.25]; (d) no non-finite
  replica in any arm; (e) P-RtN mean dA ≥ +0.3.
- **F_P (refutes "the penalty is in the 16-bit arithmetic").** Π ≥ 2 at ≥ 3 of 5 cells: the penalty survives a single
  store, i.e. it lives in the stored populations BGK rebuilds, not in the arithmetic.

**Smoke** (`scripts/v14_psmoke.py`, `results/v14_psmoke.txt`; not part of the design). BF16 16 × 16 at chi 0.03 (2 − omega 0.0091), 4 replicas, 0.3 decay time, and the 2e-3 cell for 0.2 decay
time. At U = 0.08 the 16 × 16 cell has U k / (2 − omega) = 3.5, beyond the fp64 boundary, and every arm blew up,
including P-RtN (a choice error in the smoke, consistent with diagnosis A). At U = 0.02 (0.87), D_once / floor at t = 0
was 0.87 for P-SR BGK and irb and 0.88 for P-SR TRT, against 13.2 for 16-bit SR BGK. theta_rms at 0.3 decay time
was 0.015 (BGK), 0.014 (irb) and 0.026 (TRT) under P-SR, against 0.046 for 16-bit SR BGK. Under P-SR it was 1.6–2.0
times pred_once (4 replicas, sampling error ≈ 35 %; at 0.3 decay time the walk, ∝ t^3/2, is still small against the
across-amplitude part of theta). pred_floor of TRT was 1.95 times that of BGK, which is why P5 measures TRT against its
own floor. The P-RtN modulus error was not printed: P6 is registered before it is looked at. The 2e-3 cell stayed
finite in both arms that were run (16-bit SR BGK and P-SR BGK).

**Cost.** Measured on host B at load 19–33: 1.9–2.7 µs per node-step-replica for P-SR BGK and irb, 1.9 for P-RtN, 4.0 for
P-SR TRT and 2.0–2.6 for 16-bit SR BGK, each with its companion. These are the rates `p_cost` assumes (v13's × 1.3;
TRT × 1.5). Block P: 20 runs, 9.8 core-h (`estimate-P`), at most 20 core-h with a ×2 margin. Run with 4 workers,
nice 19. Used so far in v14: probes ≈ 2, R ≈ 4, Q 5.2, diagnosis ≈ 1.5, P smoke ≈ 0.2 core-h.

## 8. Blocks S, T, B — filling the map (registered; decision of 2026-11-16 to write v14 as the map of where the rounding enters)

Written and pushed before any run of these blocks. Code `m_specs`, `m_one`, `trunc_specs`, `trunc_one` (salt `hw14M`),
smoke `scripts/v14_msmoke.py`. Flow: the decaying shear wave u_x = U sin(k y), k = 2π/N_y, D2Q9, populations stored
as 36 (f − w), every node dithered independently, fp64 companion from the same initial state, 32 replicas in every
run. "FP32 arithmetic" = every operation of the collide-stream update in FP32 RtN, then the populations rounded once
to the 16-bit format by SR ("SR store") or RtN ("RtN store"), as in block P. Records 20 times per decay time: theta
and the modulus error dA against the companion, dJ_x, dJ_y, dM (eps), the relative energy of the velocity difference,
non-finite replicas, and the companion against the analytic wave. Every N × N condition has U k / (2 − omega) ≤ 1.03,
below the fp64 stability boundary (≤ 1.96 stable).

N × N conditions of S and T:

| name here | N_x × N_y | k | U | 2 − omega | format | chi | U k / (2 − omega) |
|---|---|---|---|---|---|---|---|
| (i) | 24 × 24 | 2π/24 | 0.08 | 0.0203 | BF16 | 0.03 | 1.03 |
| (ii) | 38 × 38 | 2π/38 | 0.08 | 0.0501 | BF16 | 0.03 | 0.26 |
| (iii) | 38 × 38 | 2π/38 | 0.02 | 0.0501 | BF16 | 0.03 | 0.07 |
| (iv) | 38 × 38 | 2π/38 | 0.08 | 0.0501 | FP16 | 0.24 | 0.26 |

(i)–(iii) are v13 conditions. (iv) is new: the FP16 condition of v13 is 66 × 66, which costs 2.5 core-h per arm and
decay time at 32 replicas; (iv) replaces it at the lattice and omega of (ii).

### S — the total-momentum correction with FP32 arithmetic

**Question.** Block Q removed the walk of the mean flow in all-16-bit arithmetic. Does the same correction remove what
remains at the store floor when the arithmetic is FP32?

**Design.** Conditions (i) and (ii), one decay time. The correction of block Q (every n steps the exact total momentum
is compared with its initial value and the defect added back with the equilibrium weights). Arms: SR store, BGK:
none, n = 1, n = 256, the correction added by SR; RtN store, BGK: none, n = 1, n = 256, added by RtN; SR store,
increment-form MRT (irb): none, n = 1. Ratio = theta_rms / theta_rms of the uncorrected arm with the same store and
collision.

**Prediction.** With FP32 arithmetic BGK has no across-amplitude excess (block P), so the correction should cut theta
as it did for the projected collision in Q (0.04–0.07), not as for all-16-bit BGK (0.13–0.21). RtN store: the phase
error and rms dJ_y were smaller than the SR store's in about the same proportion in block P, so it is read as a walk
too and the correction should cut it; this is the less certain half.

- **S1.** SR store, BGK, n = 1 and n = 256: ratio ≤ 0.3 at 4 of 4.
- **S2.** SR store, irb, n = 1: ratio ≤ 0.3 at 2 of 2.
- **S3.** RtN store, BGK, n = 1 and n = 256: ratio ≤ 0.5 at 4 of 4.
- **S4.** n = 1, all three pairs: rms dJ_y ≤ 0.2 times the uncorrected arm's at 6 of 6.
- **S5.** No side effect: mean dA of each corrected arm within 3 standard errors of its uncorrected arm; rms dM ≤ 2
  times the uncorrected arm's.
- **F_S.** SR store, BGK, n = 1: ratio > 0.6 at either condition. Then the map entry "the walk at the store floor is
  removed by the correction" does not hold for FP32 arithmetic and is written so.

### T — the RtN store with FP32 arithmetic

**Question.** Block P found, against its registered prediction and with 4–8 replicas, that a RtN store does not stall
the wave within one decay time and has a smaller phase error than the SR store. Does that hold with 32 replicas, for
other collisions, later in the decay, and on 1 × N_y, where all-16-bit RtN stagnates?

**Design, N × N.** Conditions (i)–(iv). RtN store with BGK, irb and TRT at Lambda = 1/4; SR store with BGK. One decay
time, except BGK with the RtN store at (i), (ii), (iv) and BGK with the SR store at (i), (ii): three decay times.

**Design, 1 × N_y.** U = 0.01, omega ≈ 1.9 (2 − omega 0.097–0.103), the setting of v11's thresholds:

| format | chi = 0.03 | chi = 0.1 | chi = 0.3 |
|---|---|---|---|
| BF16 | 1 × 54 | 1 × 30 | 1 × 17 |
| FP16 | 1 × 154 | 1 × 84 | 1 × 49 |

Arms: all-16-bit RtN BGK (the reference that should stagnate) and FP32 arithmetic with the RtN store, BGK, three decay
times each; FP32 arithmetic with the RtN store, irb and TRT, one decay time.

**Definitions.** "Stalled at one decay time": mean dA ≥ +0.3 (a wave that stopped at t = 0 has dA = e − 1 = 1.72).
"Decay rate late": −d ln(mean modulus)/dt over 2–3 decay times divided by nu k² (1 for the companion).

**Prediction.** No stall on N × N for any collision (block P; post hoc reading: each step changes a stored population
by much more than one ulp, so the rounding error of the store is not tied to the decrement). On 1 × N_y this is a
guess: the same argument says no stall, but block P's prediction of this kind was wrong once, and the 1 × N_y state has
no independent rows to average. Registered as predicted "no stall", low confidence.

- **T1.** N × N, one decay time, RtN store: mean dA in [−0.10, +0.05] at 4 of 4 for each of BGK, irb, TRT.
- **T2.** N × N, BGK, RtN store, (i), (ii), (iv): decay rate late in [0.7, 1.3] at 3 of 3 ("does not stall later").
  Reported with mean dA at 2 and 3 decay times.
- **T3.** N × N, BGK, one decay time: theta_rms(RtN store) / theta_rms(SR store) ≤ 1 at 4 of 4 (block P: 0.37–0.72).
- **T4.** N × N, RtN store: theta_rms of irb and of TRT within [0.5, 2] of BGK's at 4 of 4 each (the collision form
  does not matter much). No strong prior: a deterministic rounding need not behave like SR here.
- **T5.** 1 × N_y, reference: all-16-bit RtN BGK is stalled at one decay time at chi = 0.03 in both formats. A
  condition where the reference is not stalled is not a test of T6 and is reported as such.
- **T6.** 1 × N_y, FP32 arithmetic with the RtN store, at every condition where the reference is stalled: not stalled
  (mean dA < +0.3) for BGK, irb and TRT. If it is stalled for BGK at any such condition, the map entry "stagnation
  belongs to rounding inside the update" is false as stated and becomes "on N_x > 1 only".
- **T7.** 1 × N_y, BGK, RtN store: decay rate late in [0.7, 1.3] wherever T6 holds.

### B — round-off against the truncation error of the scheme

**Question.** At which resolution and relaxation rate does each round-off error equal the error the scheme has anyway?

**Truncation error.** The scheme in fp64 (constants of the format) from the exact state on 1 × N_y (the flow does not
depend on x), against the Navier–Stokes solution u_x = U exp(−nu k² t) sin(k (y − U0y t)), nu from the rounded
relaxation constant, at one decay time: dA_tr (modulus) and theta_tr (phase, unwrapped over 20 marks), e_tr =
sqrt(dA_tr² + theta_tr²). Scan: N_y = 16, 24, 38, 54, 66, 96, 128; 2 − omega = 0.0203, 0.0501, 0.1; U = 0.02, 0.08;
uniform cross-flow U0y = 0, 0.02, 0.08; plus every condition of the round-off records below.

**Round-off error.** e_ro = sqrt(theta_rms² + rms(dA)²) against the companion at one decay time, per configuration:
all-16-bit SR BGK and irb (v13 records, `results/v13s_runs.jsonl.gz`; the Q records at (i), (ii)); FP32 arithmetic
with the SR store and with the RtN store (block P, 4–16 replicas at 66 × 66; block T); with the correction (blocks Q,
S). The mean-flow offset (k = 0) is not in e_ro; the relative energy of the whole velocity difference is reported
beside it. R = e_ro / e_tr.

**New round-off runs.** Condition (ii) with a uniform cross-flow U0y = 0.02 and 0.08, one decay time: all-16-bit SR
BGK, all-16-bit SR irb, FP32 arithmetic with the SR store (BGK), with the RtN store (BGK), and SR store with the
correction every step. (v13's adversary block D found the single-step walk rate 2.75–163 times higher with such a
flow in all-16-bit arithmetic.) theta is unwrapped over the 20 marks per replica.

**Prediction.** Without cross-flow the truncation error of the decay rate is of order k²/12 (0.6 %, 0.2 %, 0.08 % at
N_y = 24, 38, 66), while the measured phase errors are 0.8–8 % with FP32 arithmetic and a BF16 SR store: round-off
exceeds truncation there. With a cross-flow both grow (the Galilean phase error of the scheme over k U0y / (nu k²)
radians of advection; the walk rate by block D), and I have no prediction of which wins.

- **B1.** U0y = 0, the five v13 N × N conditions: R ≥ 1 for FP32 arithmetic with the SR store at ≥ 4 of 5.
- **B2 (the outcome that would make the map irrelevant in practice).** If R < 1 at ≥ 4 of 5 of those conditions for
  both FP32-arithmetic configurations (SR store and RtN store), the paper says that with FP32 arithmetic the round-off
  error is below the truncation error throughout the tested range, and the map is of interest for all-16-bit
  arithmetic only. The same rule is applied separately at U0y = 0.02 and at 0.08 on condition (ii) (both
  configurations R < 1 → said so for flows with a mean velocity of that size).
- **B3 (descriptive).** e_tr against N_y at each 2 − omega, U, U0y: fitted exponent p (expected ≈ 2 at U0y = 0). For
  each SR configuration and condition, the lattice size N* at which R = 1 at fixed omega and U, from e_ro ∝ N (the
  walk law on N × N at one decay time) and e_tr ∝ N^(−p): N* = N R^(−1/(1+p)); and the 2 − omega at which R = 1 at
  fixed N, from e_ro ∝ nu^(−3/2) and e_tr interpolated in the scan, given only inside the scanned range. For the RtN
  store there is no law: R at the measured conditions only. These crossings are extrapolations by scaling, not
  measurements, and are labelled so.

### Smoke (not part of the design)

`results/v14_msmoke.txt`; no design condition was run. BF16 16 × 16 (chi 0.03, 2 − omega 0.0091, U = 0.02), 4
replicas, 0.3 decay time, FP32 arithmetic, BGK: theta_rms 0.0067 (SR store) and 0.0064 (RtN store) without the
correction, 0.0036 and 0.0012 with it every step (rms dJ_y 27 → 0.05 eps and 24 → 0.19 eps); with a cross-flow
U0y = 0.02 the SR store gives 0.032. BF16 1 × 20 (chi 0.2, U = 0.01), 0.3 decay time: all-16-bit RtN BGK has mean
dA = +0.30 (a full stop would give +0.35), FP32 arithmetic with the RtN store +0.0004. So the smoke has already
shown one 1 × N_y case without a stall; the prediction of T6 is made knowing that. The companion against the
analytic wave: modulus −1.7 % at 0.3 decay time on N_y = 16 and −1.1 % on N_y = 20, i.e. the truncation error is
several times the k²/12 estimate written in the prediction of B (left as written; B1 is kept). Everything stayed
finite.

### Cost

Smoke rates on host B at load ≈ 30: 1.8–2.3 µs per node-step-replica. `estimate-M`: S 12 runs 3.7 core-h, T (N × N) 16
runs 6.9, T (1 × N_y) 24 runs 2.6, B 10 runs 3.6; 62 runs, 16.7 core-h; the fp64 scan (136 runs) is seconds. Run with
4 workers, nice 19. Budget 20 core-h.

## 9. Block U — a uniform mean flow: is the RtN store biased, and does SR stay zero-mean? (registered)

Written and pushed before any run of this block. Code `u_specs`, `u_trunc_specs`, runner `m_one` / `trunc_one` of §8
(salt `hw14U`), smoke `scripts/v14_usmoke.py`. It turns the one unregistered observation of block B (BF16 38 × 38: with
a cross-flow the RtN store displaced the wave by −0.49 and −3.34 rad in every replica) into a registered test on
several conditions.

**Flow.** The decaying shear wave with a uniform mean flow, u_x = U sin(k y) + U0x, u_y = U0y, k = 2π/N_y, U = 0.08,
D2Q9 on a periodic N × N lattice, populations stored as 36 (f − w), every node dithered independently, fp64 companion
from the same initial state, one decay time T = 1/(nu k²), 32 replicas per run.

| N_x × N_y | k | 2 − omega | format | chi | U k / (2 − omega) |
|---|---|---|---|---|---|
| 38 × 38 | 2π/38 | 0.0501 | BF16 | 0.03 | 0.26 |
| 38 × 38 | 2π/38 | 0.0501 | FP16 | 0.24 | 0.26 |
| 24 × 24 | 2π/24 | 0.0203 | BF16 | 0.03 | 1.03 |

Mean flows (U0x, U0y): (0, 0); across the wave (0, 0.02), (0, 0.08); along x (0.02, 0), (0.08, 0). FP16 on 24 × 24
and a 66 × 66 lattice are left out for cost (66 × 66 is 2 core-h per arm at 32 replicas).

**Arms** (FP32 arithmetic = the update in FP32 RtN, then one rounding of the populations to the 16-bit format):

- every lattice, every mean flow: FP32 with the SR store and with the RtN store, BGK;
- every lattice, mean flows (0, 0), (0, 0.08), (0.08, 0): the same two with the total-momentum correction of block Q
  every step (added by SR with the SR store, by RtN with the RtN store);
- BF16 38 × 38, (0, 0.08) and (0.08, 0): FP32 with either store, increment-form MRT (irb); (0, 0.08) only: TRT at
  Lambda = 1/4 with either store;
- all-16-bit SR BGK: every lattice at (0, 0.08), (0.08, 0), and BF16 38 × 38 also at (0, 0.02), (0.02, 0); all-16-bit
  SR irb: BF16 38 × 38 at (0, 0.08), (0.08, 0). (At rest these references exist: v13 and block Q.)

**The ensemble for RtN.** A RtN run is deterministic, so its 32 replicas must differ in the state, not in the
rounding: replica r starts from the wave shifted by r/32 of a lattice spacing along y, and each node is dithered as
in every other run. SR arms use the unshifted wave with 32 independent dithers and rounding streams. Reported
separately for theta, dJ_x, dJ_y (eps) and dA: the mean over replicas, its standard error, and the standard deviation.

**Definitions.** For a quantity q with replica mean m, standard deviation s and standard error se = s/√32: "common
drift" = |m| ≥ 5 se and |m| ≥ s; "zero-mean" = |m| ≤ 3 se. theta is the phase of the Fourier coefficient of u_x at the
wave's wavenumber relative to the companion's, unwrapped along the 20 marks; positive theta = displaced along +y.

**R, defined in one place.** R = e_ro / e_tr, both at one decay time T = 1/(nu k²), nu from the rounded relaxation
constant.
- e_ro = sqrt(⟨theta²⟩ + ⟨dA²⟩), the averages over the 32 replicas (not centred: a common drift counts), theta as
  above, dA = |c| / |c_fp64| − 1 with c the Fourier coefficient of u_x at the wave's wavenumber; i.e. the relative
  error of the complex wave amplitude of the 16-bit run against its fp64 companion, to first order.
- e_tr = sqrt(theta_tr² + dA_tr²): the same two quantities for the scheme in fp64 (exact initial state, 1 × N_y, the
  constants of the format, the same mean flow) against the Navier–Stokes solution
  u_x = U exp(−nu k² t) sin(k (y − U0y t)) + U0x.
- Not in R: the change of the mean flow itself (k = 0) and anything outside the wave's wavenumber; the relative
  energy of the whole velocity difference is reported beside it.

**Mechanism expected for the RtN drift, and what would falsify it.** In block B the total cross-momentum fell (mean
dJ_y = −6.3e3 and −4.3e4 eps for U0y = +0.02, +0.08, i.e. 1 % and 4 % of the mean flow), most of it in the first
quarter of the decay time, and the wave lagged. Reading: a stored population that carries a mean flow is dominated by
a nearly uniform part, and the RtN store rounds the small changes that advection makes to it in a biased way (as in
stagnation: changes below half a spacing are rounded back), so momentum is lost while the wave, the non-uniform part,
is large; the lost mean flow then advects the wave too slowly. This predicts: (a) the momentum along the mean flow is
lost, never gained; (b) the loss is in the direction of the mean flow, so a flow along x loses J_x and does not
displace the wave; (c) in units of eps the loss is of the same order in FP16 and BF16, so the phase lag is about 8
times smaller in FP16; (d) restoring the total momentum removes most of the lag. Falsified if the momentum along the
flow is gained at any condition, if a flow along x displaces the wave as a common drift larger than the SR spread, or
if the correction leaves more than half of the lag.

**Criteria.**

- **U1 (the repeat).** BF16 38 × 38, RtN store, BGK, U0y = 0.02 and 0.08: theta has a common drift, negative, with
  |mean| ≥ 0.2 and ≥ 1.0 rad. (Block B: −0.49, −3.34.)
- **U2 (other conditions).** RtN store, BGK, U0y = 0.02 and 0.08 on FP16 38 × 38 and BF16 24 × 24: theta has a common
  drift, negative, at 4 of 4, and |mean theta| ≥ 2 times theta_rms of the SR store at the same condition at 4 of 4.
- **U3 (loss, not gain).** RtN store, BGK, every one of the 12 conditions with a mean flow: the mean of the momentum
  difference along the flow (dJ_y for U0y, dJ_x for U0x) is negative with a common drift, at 12 of 12.
- **U4 (scaling with the flow).** RtN store, BGK, each lattice: mean dJ along the flow at 0.08 divided by that at 0.02
  in [2, 16] for both directions (6 of 6). (Block B: 6.8.)
- **U5 (scaling with the format).** 38 × 38, RtN store, BGK: mean dJ_y in eps, FP16 / BF16, in [1/4, 4] at U0y = 0.02
  and 0.08; mean theta, FP16 / BF16, in [1/32, 1/2].
- **U6 (a flow along x does not displace the wave).** RtN store, BGK, U0x = 0.02 and 0.08, three lattices: |mean
  theta| ≤ theta_rms of the SR store at the same condition, at 6 of 6.
- **U7 (the correction with the RtN store).** U0y = 0.08, three lattices: |mean theta| with the correction ≤ 0.5 times
  that without, at 3 of 3. Reported: whether a common drift remains.
- **U8 (SR is zero-mean).** Every SR arm of the block with FP32 arithmetic (SR store with and without the correction,
  BGK and irb): theta, dJ_x, dJ_y zero-mean. With 3 quantities on about 26 arms, a few excursions beyond 3 se are
  expected by chance; pass = at least 95 % of the (arm, quantity) pairs zero-mean and none beyond 5 se.
- **U9 (the correction with the SR store).** (0, 0.08) and (0.08, 0), three lattices: theta_rms with the correction ≤
  0.3 times that without at 6 of 6.
- **U10 (R).** (i) BF16, every mean flow, both lattices: R ≥ 1 for FP32 with the SR store and with the RtN store,
  uncorrected (20 of 20). (ii) Every lattice and mean flow where it was run: R ≤ 3 for FP32 with the SR store and the
  correction (9 of 9). (iii) U0y ≠ 0, every lattice: R of the RtN store > R of the SR store (6 of 6). FP16 without
  correction: reported, no prediction (block B: 0.7–0.9 at rest).
- **U11 (collision).** BF16 38 × 38, (0, 0.08) and (0.08, 0): irb within [0.5, 2] of BGK in theta_rms (SR store) and
  in mean dJ along the flow (RtN store). TRT at Lambda = 1/4 at (0, 0.08): reported, no prediction.
- **F_U (what would undo the map entry "the RtN store is biased with a mean flow; the SR store is not").** U1 fails,
  or U2 holds at fewer than 2 of 4, or U8 fails. Then the entry is withdrawn or restricted to the conditions where it
  held, and written so.

The amplitude (mean dA, sd) is reported for every arm without a criterion. The two unexplained results of §8 (TRT
with a RtN store on 1 × N_y; the amplitude bias at rest) are not pursued here.

### Smoke and the stability of the scheme with a mean flow (not part of the design)

`results/v14_usmoke.txt`. No 16-bit run of a design condition was made. (a) BF16 16 × 16 (chi 0.03, 2 − omega
0.0091, U = 0.02), 4 replicas, 0.3 decay time, FP32 arithmetic, RtN store with the per-replica shift: at rest mean
theta −0.002 ± 0.003, mean dJ_x +21 eps; with U0x = 0.02 mean dJ_x = −202 eps and theta +0.007 ± 0.011 (no
displacement beyond the spread); with the correction mean dJ_x +14, theta +0.001 ± 0.004. The SR store with
U0x = 0.02: mean dJ_x −60, theta +0.010 ± 0.008. So the smoke has shown one case of a loss along x without a
displacement; predictions (b) and U6 were written knowing the block B result only and are kept. (b) The scheme in
fp64 from the dithered state on each design lattice with each mean flow, one decay time: finite everywhere, the
energy in x-dependent parts at most 9e-7 of the wave, the modulus within 1.5 % of the analytic wave. The design
conditions are stable with these mean flows.

### Cost and pick-up

`estimate-U`: 64 runs, 18.1 core-h by `m_cost` (which carries a ×1.2 margin; the smoke rate was 1.6–2.0 µs per
node-step-replica), plus 15 fp64 runs (seconds). Budget 20 core-h. Run with 8 workers, nice 19 (load 6–8 before the
start). Pick-up: one tsp job writes `raw/u/v14U_runs.jsonl` and `raw/u/v14U_trunc.jsonl` on host B; when the queue shows
it finished, the records are copied to `results/`, `analyse-U` (written and pushed before the runs) is run, and the
verdicts are written.

## 10. Block V — all-16-bit arithmetic against the control: the numbers the re-oriented outline lacks (registered)

Written and pushed before any production run of this block. Code `v_specs`, `vc_specs`, `vd_trunc_specs`, runners
`m_one`, `vc_one`, `trunc_one` (salt `hw14V`), smoke `scripts/v14_vsmoke.py`. The subject of the paper is the LBM with
every operation in 16 bits ("all-16-bit"); "the control" is FP32 arithmetic with one SR rounding of the populations to
the 16-bit format (blocks P, S, T, U). The block has four parts, a–d, as listed in `paper/v14-outline.md` (not in this public snapshot).

**Flow.** The decaying shear wave with a uniform mean flow, u_x = U sin(k y) + U0x, u_y = U0y, k = 2π/N_y, D2Q9 on a
periodic N × N lattice, populations stored as 36 (f − w), every node dithered independently, fp64 companion from the
same initial state, one decay time. Parts a–c use the lattices and mean flows of block U: BF16 38 × 38 and FP16
38 × 38 (2 − omega 0.0501), BF16 24 × 24 (0.0203), U = 0.08, (U0x, U0y) = (0, 0), (0, 0.02), (0, 0.08), (0.02, 0),
(0.08, 0); 32 replicas. The control values are those of block U at the same conditions (`results/v14U.json`), not
rerun. Definitions as in §9: for a quantity with replica mean m, standard deviation s and standard error se, "common"
= |m| ≥ 5 se and |m| ≥ s; "zero-mean" = |m| ≤ 3 se; R as defined in §9.

### a — all-16-bit RtN with the increment collision

**Arms.** All-16-bit RtN, increment-form MRT (irb), at the 15 conditions (3 lattices × 5 mean flows); all-16-bit RtN
BGK as a reference at rest and at (0, 0.08), (0.08, 0). RtN is deterministic: replica r starts from the wave shifted
by r/32 of a lattice spacing along y, plus the dither, as in block U. Compared with all-16-bit SR irb at the same
condition (part b).

**What decides the wording of condition 1.** At each condition the RtN increment run is classified:

- *biased* if any of: (A) stalled, mean dA ≥ +0.3; (B) the amplitude error dA is common and |mean dA| ≥ 2 × the rms of
  dA of the SR run; (C) with a mean flow, the momentum difference along the flow is common and |mean| ≥ 2 × its rms in
  the SR run; (D) with a flow across the wave, theta is common and |mean theta| ≥ 2 × theta_rms of the SR run;
- *indistinguishable from SR* if none of A–D and e_ro(RtN) / e_ro(SR) in [0.5, 2] (e_ro of §9);
- *neither* otherwise (reported as such).

Outcomes, fixed now:

- **(i) "SR is necessary in all-16-bit arithmetic for any collision"**: biased at ≥ 8 of the 12 conditions with a
  mean flow, or at 3 of 3 at rest.
- **(ii) "SR is necessary with BGK only"**: indistinguishable at ≥ 12 of the 15 conditions, including ≥ 10 of the 12
  with a mean flow.
- **Neither**: the wording follows the count, by format: "(i) in BF16" if biased at ≥ 7 of the 10 BF16 conditions;
  for FP16 whatever its 5 conditions show.

**Prediction.** (i), carried by BF16. From the control (block U: the RtN store loses momentum along a mean flow at
12 of 12, lags with a cross-flow, and biases the amplitude by −2 % at rest in BF16) and from v13's post hoc points
(all-16-bit RtN, projected, N_x = 4, 16: decay rate off by 2.8 %), I expect: biased at 10 of 10 BF16 conditions
(B at rest; C, and D across the wave, with a mean flow); in FP16 biased at fewer than half (the control's bias was
1.2 times the SR spread there). No stagnation (A) at any condition. The BGK reference: errors of the order of the
signal (v13: relative error energy 0.27–7), reported, no criterion.

### b — all-16-bit SR with the increment collision: the accuracy of the control, and the correction

**Arms.** All-16-bit SR irb at the 15 conditions; the same with the total-momentum correction every step (added by
SR) at rest and at (0, 0.08), (0.08, 0) on the three lattices.

- **Vb1 (same accuracy).** theta_rms(all-16-bit SR irb) / theta_rms(control: SR store, BGK, block U) in [0.7, 1.4] at
  ≥ 13 of 15, and the sd of dA in [0.7, 1.4] of the control's at ≥ 13 of 15. (Block P: 0.76–1.18 at rest.)
- **Vb2 (zero-mean).** theta, dJ_x, dJ_y of the 15 uncorrected and 9 corrected runs: ≥ 95 % of the (run, quantity)
  pairs within 3 se and none beyond 5 se.
- **Vb3 (the correction works in all-16-bit arithmetic).** theta_rms with the correction ≤ 0.3 × without, at 9 of 9;
  mean dA within 3 se of the uncorrected run's.
- **Vb4 (the same level as the corrected control).** e_ro(all-16-bit, corrected) / e_ro(control, corrected; block U)
  in [0.5, 2] at 9 of 9. Reported: R of each; expectation from block U: BF16 0.6–0.9 at rest and 1.3–4.0 at a mean
  flow of 0.08, FP16 0.1–0.3.

### c — single-step kick variances in both arithmetics

**Design** (`vc_one`). At rest on the three lattices, from the fp64 trajectory at 0, 0.2, 0.6 and 1 decay time
rounded once by SR (8 replicas, 64 draws each): the variance D of the total J_y kick (eps²) and the variance kappa of
the relative kick of the modulus of the wave's Fourier coefficient, in eps² / (N_x N_y), for one SR step of all-16-bit
irb, all-16-bit BGK, and the control (FP32 step, SR store, BGK).

- **Vc1.** kappa(all-16-bit irb) / kappa(control) in [0.7, 1.4] at ≥ 10 of the 12 (lattice, time) points, and the same
  for D.
- **Vc2 (reported, expectation).** kappa(all-16-bit BGK) / kappa(control) ≥ 5 and D ratio ≥ 5 at every point (v13:
  kick variance 51–92 times on 1 × N_y at U = 0.01; D 11–16 times the floor).

### d — 2 − omega = 0.0020

Block P had one condition there (FP16 24 × 24, U = 0.01): all-16-bit SR irb at 1.51 times the control. Four more, all
with U k / (2 − omega) ≤ 0.98 (stable in fp64; checked in the smoke): FP16 24 × 24 at U = 0.005 (16 replicas); FP16
16 × 16 at U = 0.005 and 0.0025; BF16 16 × 16 at U = 0.005 (32 replicas). Arms: all-16-bit SR irb and the control (SR
store, BGK). Larger lattices are left out for cost (38 × 38 is 3 core-h per arm at this viscosity).

- **Vd1.** ratio = theta_rms(all-16-bit SR irb) / theta_rms(control). "The gap near omega = 2 is general": ratio ≥ 1.3
  at ≥ 3 of 4. "Not general": ratio in [0.7, 1.3] at ≥ 3 of 4. Otherwise mixed, reported by condition.
- Prediction: general (weak; from one condition and from 16-bit irb sitting 1.48 times its law there).
- Non-finite replicas and R are reported.

### Smoke (not part of the design)

`results/v14_vsmoke.txt`. No 16-bit run of a design condition was made. BF16 16 × 16 (chi 0.03, 2 − omega 0.0091,
U = 0.02), 4 replicas, 0.3 decay time, all-16-bit RtN with increment-form MRT: at rest mean dA = −8.2 % (sd 0.2 %),
theta +0.001 ± 0.007; with U0y = 0.02 theta = −0.26 ± 0.02 rad, mean dJ_y = −1.1e3 eps, dA −7.3 %. All-16-bit SR
irb with the correction: theta +0.001 ± 0.004, mean dJ_y −0.03 eps. So the smoke has already shown one lattice on
which the RtN increment run is biased in the sense of B, C and D; the prediction of part a was written from
block U and is kept, and the outcome rules were fixed before the smoke was read. The single-step sampler on the
same lattice: kappa 0.10–0.16 (all-16-bit irb) against 0.08–0.16 (control), D 0.10–0.48 against 0.10–0.40 (store
floor 0.10–0.46). The fp64 scheme at the four conditions of part d: finite, energy in x-dependent parts at most
2e-7 of the wave after one decay time.

### Cost and pick-up

`estimate-V`: part a 24 runs 8.0 core-h, part b 24 runs 9.8, part d 8 runs 3.8; 56 runs, 21.5 core-h by `m_cost`,
which carries a ×1.2 margin and overestimated the earlier blocks (S, T, B: 16.7 estimated, 11.2 used; U: 18.1,
12.5), so about 15 core-h is expected against the budget of 20; parts c (9 single-step runs) and the fp64 runs are
minutes. Run with 8 workers, nice 19 (load 5–6 before the start). Pick-up: one tsp job writes
`raw/v/v14V_runs.jsonl` (56 lines), `raw/v/v14V_kicks.jsonl` (9) and `raw/v/v14V_trunc.jsonl` (4) on host B; when it has
finished the records are copied to `results/` and `analyse-V` (committed before this registration) is run.

## 11. Block W — TRT "at Lambda = 1/4" with the odd rate stored as the small number (registered)

Written and pushed before any production run of this block. Raised by the author on reading the v14 draft: the
sentence "sigma_- = fl(2 − omega_-); Lambda = 1/4 means omega_- = 2 − omega" stores the odd constant on the
ill-conditioned side.

**What the code did (checked in `scripts/v13_square.py`, `scripts/v13_counter.py`, `scripts/v11_controls.py`).** For
the rates "l4" every kernel stores sigma = fl(2 − omega) for the even part and sigma_m = fl(omega) for the odd part,
both rounded once to the 16-bit format, and relaxes the odd part as fl(fl(sigma_m g) − g) (in the increment forms
fl(fl(sigma_m n) − 2 n)). The effective odd rate is therefore 2 − fl(omega), resolved only to the spacing of [1, 2):
2^-10 in FP16, 2^-7 in BF16. The FP32-arithmetic control and the fp64 companions use the same two constants, so the
round-off comparisons are consistent, but the scheme compared is TRT at the effective Lambda of
`results/v14W_consts.md` (`scripts/v14_trt_consts.py`), not at 1/4: in BF16 Lambda = 0.216 (2 − omega = 0.0203), 0.267
(0.0501), 0.213 (0.02), 0.241–0.250 (≈ 0.1); in FP16 0.248–0.256; and at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16)
fl(omega) = 2 and the odd part is not relaxed at all (found in the probes of §1).

**The well-conditioned form** (rates "l4w", `_sq` only; old form untouched and bit-identical). The odd rate is stored
as the small number itself, som = fl(omega_-) = fl(2 − omega), which for Lambda = 1/4 is the stored sigma; the odd part
is relaxed as fl(g − fl(som g)), and in the increment forms the odd moments receive −fl(som n). Then omega_- = sigma =
2 − omega_eff, and Lambda is 1/4 exactly for the effective omega. Checked on 1 × N_y against exact rational arithmetic
with correct rounding, both forms, RtN and rounding toward zero, FP16 and BF16 (`tests/test_sq_trt_exact.py`). The old
runs stay in the records; the new form is a new arm.

**Other constants checked for the same pattern** (a factor near 1 or 2 formed from a small parameter and rounded as
the large number): the even rate and the BGK rate are stored as sigma = fl(2 − omega) (well-conditioned); the
projected and increment-form MRT collisions with BGK rates use sigma for every non-conserved moment (well-conditioned);
with "l4" rates their odd moments used sigma_m = fl(omega), the same defect (v13 block M: imx/l4, irb/l4, proj/l4,
mrt/l4), fixed by "l4w" in `_sq`; the equilibrium constants 9/2, 3, 3/2, the weights 16, 4, 1 and the divisors 36, 12
are exact in both formats; fl(36 + M) and (9/2 c·u + 3) are sums of a large and a small number, with a relative error of
one rounding in the result, not a mis-stated small parameter.

**Flow and conditions.** The decaying shear wave u_x = U sin(k y) (+ a uniform mean flow where stated), k = 2π/N_y,
32 replicas, one decay time; "control" = FP32 arithmetic with one 16-bit store.

- **a, single steps** (`wa_one`): 1 × 32, U = 0.01, omega = 1.5, 1.7, 1.9, 1.95, 1.98, FP16 and BF16; one fully 16-bit
  SR step from 16 dithered initial states, 128 draws each: rms change of the total mass and of the total momentum
  (eps), and kappa; BGK, TRT old form, TRT new form, increment-form MRT.
- **b, phase error against the store floor**: BF16 24 × 24 (U = 0.08, 2 − omega 0.0203), 38 × 38 (U = 0.08 and 0.02,
  0.0501); fully 16-bit SR and the control with an SR store, each in both forms (the old form rerun with the same
  seeds). Floor: v13's floor theta of TRT at the same lattice (`results/v13s.json`).
- **c, the control with a RtN store**, new form: the four N × N conditions of block T and its six 1 × N_y lattices
  (omega ≈ 1.9, U = 0.01, chi = 0.03, 0.1, 0.3, BF16 and FP16), where the old form stopped decaying at four of six.
- **d, a mean flow of 0.08 across the wave**, BF16 38 × 38, control with the SR and the RtN store, new form (old:
  block U).
- **e, 2 − omega ≤ 0.002**: the scheme in fp64 from the dither, 24 × 24, 2 − omega = 0.002 and 0.0002, U = 0.005 and
  0.01, constants of BF16 and FP16, BGK, TRT old, TRT new, 30 flow-through times (`we_one`); and fully 16-bit SR TRT
  in both forms on FP16 16 × 16, U = 0.005, 2 − omega = 0.002, one decay time.

**What I expect, and what would count as "the earlier TRT results were artefacts of the constant".** At
2 − omega ≥ 0.02 the old Lambda is 0.21–0.27, not far from 1/4, and none of the paper's statements about TRT depends on
Lambda being exactly 1/4; the write-back argument concerns how the odd rate enters, not its value. I expect the
statements to stand. At 2 − omega ≤ 0.002 in BF16 the old form has no odd relaxation, and I expect the new form to
behave differently there. A statement counts as an artefact if the new form leaves the band of its criterion below
or flips a qualitative outcome (stalled / not stalled; stable / unstable).

- **Wa1.** New over old, per (format, omega): rms mass change, rms J_y change and kappa in [0.7, 1.4] at ≥ 9 of 10
  each.
- **Wa2 (the paper's statement).** New form: rms mass change within [0.7, 1.4] of BGK's at omega ≥ 1.9 (6 of 6): TRT
  does not remove the mass write-back.
- **Wb1.** theta_rms new / old in [0.7, 1.4] at 3 of 3, for fully 16-bit SR and for the control.
- **Wb2 (the paper's statements).** New form, fully 16-bit SR: theta_rms / floor ≥ 1.5 at 24 × 24 (old: 2.2). New
  form, control: theta_rms / floor in [0.7, 1.4] at 3 of 3 (old: 1.07–1.12).
- **Wc1.** New form on N × N with the RtN store: mean dA in [−0.10, +0.05] at 4 of 4 (not stalled, as the old form).
- **Wc2.** New form on 1 × N_y with the RtN store: stalled (mean dA ≥ +0.3) at the same four lattices as the old form
  (BF16 chi 0.03, 0.1; FP16 chi 0.03, 0.1). Low confidence: the old constants there are off by only 0.1–3.7 %, so I
  expect the stall to persist, but I have no mechanism for it.
- **Wd1.** Mean flow across the wave: mean theta with the RtN store, new / old (−2.41 rad), in [0.7, 1.4]; theta_rms
  with the SR store, new / old, in [0.7, 1.4].
- **We1.** fp64, 2 − omega = 0.002, U = 0.005 and 0.01 (BGK stable there, U k/(2 − omega) = 0.65, 1.31): the new form is
  stable (finite, energy in x-dependent parts below 1e-2 of the wave after 30 flow-through times) with both sets of
  constants (4 of 4); the old form with BF16 constants is unstable at at least one of the two. At 2 − omega = 0.0002
  (BGK itself unstable): reported, no prediction.
- **We2.** Fully 16-bit SR, FP16 16 × 16, 2 − omega = 0.002: theta_rms new / old in [0.7, 1.4] (old FP16 constant off by
  −2.3 %); no non-finite replica.

### Smoke

`results/v14_wsmoke.txt`; no design condition. `tests/test_sq_trt_exact.py`: 25 passed (both forms bit-identical to
exact rational arithmetic with correct rounding on 1 × 12, six steps, FP16 and BF16, RtN and rounding toward zero,
omega = 1.5, 1.95, 1.98). Code paths on BF16 1 × 12 and 12 × 12 (omega = 1.95, U = 0.02, 4 replicas): one SR step,
old / new: rms mass change 1.61 / 1.75 eps, rms J_y change 0.075 / 0.074, kappa 0.036 / 0.043; control with an SR
store after 0.3 decay time: theta_rms 0.0016 / 0.0011 rad (4 replicas); fp64 12 × 12 at 2 − omega = 0.002, U = 0.01,
two flow-through times: finite in both forms (old sigma_m = 2 exactly in BF16).

### Cost and pick-up

`estimate-W`: part b 12 runs 4.7 core-h, c 10 runs 1.7, d 2 runs 0.9, e 2 runs 0.7; 26 runs, 8.0 core-h by `m_cost`
(which overestimated the earlier blocks by about a third); the 40 single-step and 24 fp64 runs are minutes. Budget
10 core-h. Run with 4 workers, nice 19 (load 20 before the start). Pick-up: one tsp job writes
`raw/w/v14W_runs.jsonl` (26 lines), `raw/w/v14W_single.jsonl` (40) and `raw/w/v14W_stab.jsonl` (24); then `analyse-W`
(committed before this registration).
