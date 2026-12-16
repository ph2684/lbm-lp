# v17 registration: the mean amplitude loss of the corrected SR scheme in BF16

Registered before any production run of `scripts/v17_runs.py` (driver committed with this file; analysis
`scripts/v17_analysis.py`, committed before the first record is read). Before it was pushed the driver's self-test was
run on the run host (the split kernel with every group on is the registered kernel bit for bit, and with both halves
of the sums on it is the v15.1 FIN + SUM kernel bit for bit) and every arm was run once with 4 replicas over 1/20 of
a decay time.

## 1. What is known (records, no run)

Two referees of v16 (229b6b0) found that the text misdescribes the mean amplitude loss. In BF16, N × N nodes,
increment-form MRT, SR, correction of mass and momentum (`results/v15_2_recheck.json`, `B`; 32 replicas):

| 2 − ω | flow | N | fully 16-bit, % | mixed precision, % |
|---|---|---|---|---|
| 0.0203 | across, 0.08 | 24 | −1.05 ± 0.13 | −0.18 ± 0.15 |
| 0.0203 | across, 0.08 | 38 | −1.69 ± 0.11 | +0.09 ± 0.12 |
| 0.0203 | rest | 24 | −0.37 ± 0.10 | −0.10 ± 0.10 |
| 0.0203 | rest | 38 | −0.41 ± 0.08 | −0.04 ± 0.09 |
| 0.0203 | along x, 0.08 | 24 | −1.84 ± 0.27 | – |
| 0.0501 | along x, 0.08 | 24, 38, 66 | −0.37, −0.41, −0.78 | (pooled control +0.01) |

The v15.1 blocks G and H (`results/v15_1_mass_mech.json`; BF16 24 × 24, 2 − ω = 0.0203, cross-flow, 64 replicas)
already showed: the loss is carried by the sums that form the moments (FIN + SUM 1.23 %, all 1.02 %, the final
addition alone 0.26 %, the control 0.33 %); its exponent in the unit roundoff over 7–10 significand bits is
2.01 ± 0.07; a control with a 7-bit store loses 0.98 % (z = −6.8); its exponent in ν over 2 − ω = 0.014–0.050 is
−1.88 ± 0.13; halving U raises it (U exponent −0.56 ± 0.19), halving U_0y lowers it (+1.07 ± 0.26).

So the loss is a second-order effect of zero-mean rounding noise, and the fully 16-bit scheme has more of the noise
that matters. Which noise, and through which path, is open.

## 2. Hypotheses

No mechanism predicts the size of the loss in closed form. The runs are registered as a characterisation with stated
precision, and as a test between two candidate paths, each of which makes qualitative predictions.

- **(a) Local bias.** The zero-mean errors of the density and momentum formed in 16 bits enter the quadratic
  equilibrium (û_x û_y, û², the division by fl(36 + m)). The second moment of these errors biases the update of every
  node, whatever the spatial structure of the noise. Then the loss is carried by the density and momentum sums
  (SUMc), is present on 1 × N nodes as on N × N nodes at the same ν, flow and format, and does not change with N at
  fixed ν.
- **(b) Random advection.** The errors of the six non-conserved moments formed in 16 bits (SUMn) are written into the
  kinetic modes. Streaming turns them into velocity fluctuations that vary across the wave, and these advect the wave
  at random: an eddy diffusivity, which is a mean loss. Then the loss is carried by SUMn, needs fluctuations of u_y
  that vary along x (absent on 1 × N nodes, where u_y(y) is compressive), and grows with N on N × N nodes (more modes).
- **(c) Mean flow.** In both paths the noise scales with the size of the populations, which a mean flow raises
  whether or not it acts on the wave. A flow along x is inert in exact arithmetic. Then the loss with a flow along x
  is of the order of that with the same flow across the wave.

Under every candidate the mixed-precision scheme (FP32 step, one SR store) has at most half of the loss (v15.1
block G: 0.33 % against 1.02 %, a ratio of 0.32; block B: 0.17 and below zero).

## 3. Design (`scripts/v17_runs.py`, salt "v17")

All arms: increment-form MRT with every rate ω, SR, the correction of mass and momentum every step (totals in double
precision, added by SR), U = 0.08 unless stated, one decay time, 20 records per decay time. "16" is the fully 16-bit
scheme, "mix" the mixed-precision scheme. Expected standard errors (s.e.) of the mean of â are from the scatter of
the nearest existing arms.

| block | lattice | format | 2 − ω | flow | schemes | replicas | expected s.e. |
|---|---|---|---|---|---|---|---|
| G | 24 × 24 | BF16 | 0.0203 | across | 16 with the groups FIN + SUMc, FIN + SUMn, FIN + SUMc + SUMn, all but SUM | 64 each | 0.10 % |
| N | 66 × 66 | BF16 | 0.0203 | rest, across | 16, mix | 16 | 0.15 % |
| N | 24 × 24 | BF16 | 0.0101 | rest, across, along x | 16, mix | 32 | 0.15 % |
| N | 38 × 38 | BF16 | 0.0101 | rest, across | 16, mix | 32 | 0.12 % |
| N | 38 × 38 | FP16 | 0.0203 | rest, across | 16, mix | 32 | 0.015 % |
| N | 24 × 24 | BF16 | 0.0203 | along x | 16, mix | 32 | 0.27 % |
| U | 24 × 24 | BF16 | 0.0203 | across, U = 0.02 | 16 | 128 | 0.3 % |
| L | 1 × 24 | BF16 | 0.0501 | across | 16, mix | 512 | 0.1 % |
| L | 1 × 24 | BF16 | 0.0203 | across, rest, along x | 16, mix | 1536 | 0.1 % |
| L | 1 × 24 | BF16 | 0.0101 | across, rest | 16, mix | 3072 | 0.1 % |

The flows are U_0y = 0.08 (across) and U_0x = 0.08 (along x). Arms on 1 × N nodes run in chunks of 512 replicas with
their own seeds, pooled. The 1 × 24 replica counts are set so that a mean of 0.3 % is resolved (s.e. 0.1 %) with the
scatter scaled from the v16 records (2.8 % at rest, 2 − ω = 0.0203, times 1.4 for the flow, times √2 per halving of
ν).

**References from the records** (same scheme, same correction, other seeds): the N × N arms at 2 − ω = 0.0203
(N = 24, 38; v15.1 block B) and 0.0501 (N = 24, 38, 66; block A), and the block G arms "all", "FIN" and "control" of
v15.1 (64 replicas).

**Cost.** 29.1 core-hours at 2.5 µs per node, step and replica (the rate of the earlier registrations); the v16 runs
went at 1.8 µs, which gives about 21. The largest run (66 × 66, 16 replicas) is 3.1 core-hours. Memory: see the
smoke run in section 6. Run host B, CPU only, `nice -n 19`, at most 6 workers (4 if the load exceeds 14).

## 4. Analysis and criteria (`scripts/v17_analysis.py` → `results/v17.md`, `results/v17.json`)

L is the mean loss, −mean â over the replicas after one decay time, in per cent, and s.e. = sd/√n. An arm is
"resolved" if L/s.e. ≥ 3. Exponents are weighted least-squares slopes of ln L over resolved arms (weights (L/s.e.)²),
with the s.e. of the slope; a fit needs at least two resolved arms.

**Block G, which half of the sums.** D = L(all) − L(FIN) from the v15.1 references. Shares
s_c = [L(FIN + SUMc) − L(FIN)]/D and s_n = [L(FIN + SUMn) − L(FIN)]/D.

- G1 (replication): L(FIN + SUMc + SUMn) within 3 combined s.e. of the v15.1 FIN + SUM arm (1.23 %).
- G2 (verdict): "SUMc" if s_c ≥ 0.6 and s_n < 0.3; "SUMn" if s_n ≥ 0.6 and s_c < 0.3; "both" if both ≥ 0.3;
  otherwise "neither alone". "Not resolved" if D < 3 s.e. (a) predicts "SUMc", (b) predicts "SUMn".
- G3 (necessity): L(all but SUM) − L(FIN) ≤ 0.3 D. Predicted: pass.

**Block L, 1 × N nodes.**

- L1: ρ = L(1 × 24, across, 0.0203, 16)/L(24 × 24, same, v15.1) with its s.e. (a) predicts ρ ≥ 0.5; (b) predicts
  ρ ≤ 0.2. Between: "partly".
- L2: exponent of L in ν on 1 × 24 across (16), if two or more of the three arms are resolved. (a) predicts it within
  2 s.e. of the N × N exponent of N1; no prediction under (b).
- L3: L(mix) ≤ max(L(16)/2, 3 s.e.(mix)) at every 1 × 24 condition where L(16) is resolved. Predicted: pass.
- Reported: L at rest and along x on 1 × 24, both schemes.

**Block N, N × N nodes.**

- N1: exponent of L(16) in ν over 2 − ω = 0.0501, 0.0203, 0.0101, across, at N = 24 and at N = 38 separately.
  Predicted in [−2.6, −1.3] (H3 of v15.1). At rest: reported.
- N2: exponent of L(16) in N over 24, 38, 66 at 2 − ω = 0.0203, across and at rest. "Grows" if more than 2 s.e. above
  0, "flat" if within 2 s.e. of 0. (b) predicts "grows", (a) predicts "flat".
- N3: L(mix) ≤ max(L(16)/2, 3 s.e.(mix)) at every v17 N × N pair where L(16) is resolved. Predicted: pass at all.
- N4: FP16 38 × 38, 0.0203: L(16) ≤ L(16, BF16 38 × 38, 0.0203)/16 = 0.105 %, both flows. Second order predicts
  1/64; first order would give 1/8. Predicted: pass.
- N5: L(16, along x)/L(16, across) at N = 24, 0.0101 and 0.0203. (c) predicts [0.5, 3].
- N6 (reported, for the comparison sentence of the abstract): the mode-error ratio 16/mix of every v17 N × N pair,
  and the share L²/e_m² of the 16-bit mode error that the mean carries.

**Block U.** U1: L(U = 0.02)/L(U = 0.08, v15.1). A loss proportional to the wave (relative noise effect) predicts
[0.5, 2]; a fixed amplitude defect predicts [2.5, 6]. Between: "mixed". (v15.1 H: U = 0.04 gave 1.5.)

## 5. What the outcomes do to the text

| outcome | wording |
|---|---|
| N3 passes, N1 in band | In BF16 the fully 16-bit scheme loses amplitude on average, about as ν^(N1), reaching the measured value at 2 − ω = 0.01; the mixed-precision scheme does not. The comparison sentence of the abstract and Conclusion gives the ratios at both viscosities. "Precision portable" is restricted to FP16, and to BF16 where the loss stays below the scatter. |
| N3 fails at some pair | The loss is shared with the mixed-precision scheme there; stated with the values. |
| N4 passes | FP16 is free of the loss at the tested viscosities; stated with the bound. |
| N4 fails | The loss is not confined to BF16; the FP16 statement is withdrawn. |
| G2 "SUMc", L1 ≥ 0.5, N2 "flat" | The loss is named: a second-order bias of the equilibrium through the errors of the density and momentum formed in 16 bits. A remedy is stated as a hypothesis only (forming them in a wider format). |
| G2 "SUMn", L1 ≤ 0.2, N2 "grows" | The loss is named: random advection by velocity fluctuations from the errors of the non-conserved moments. |
| mixed outcomes | No mechanism is named; the loss is stated with its measured scalings. |
| N5 in [0.5, 3] | The text says that the loss, like the other errors, grows with the mean-flow speed whether or not the flow acts on the wave. |

A criterion that fails is named where its result is used.

## 6. Smoke run and times

- Self-test on the run host (2026-11-20 14:38 JST): `gm` = 127 equals the registered kernel and `gm` = 97 the v15.1
  FIN + SUM kernel, bit for bit; the two halves differ. Compiling parent: 2.6 GB resident.
- Smoke run (every arm, 4 replicas, 1/20 decay time; 37 of 37 recorded, no non-finite replica; peak 2.0 GiB over the
  parent and 6 workers). The analysis script ran on the smoke records through every block.
- Registration pushed: see `notes/registrations.md` (time of the push and of the first production job).
