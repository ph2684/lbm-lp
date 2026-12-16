# v20 registration: the Reynolds stress of the roundoff noise and the mean loss; the late seed-only energy

Registered before any production run of `scripts/v20_runs.py` and before the analysis of section 5 was computed. The
driver and the analysis (`scripts/v20_analysis.py`) are committed with this file; the analysis was run only on 12 × 12
test records that are not among the conditions.

## 1. Why

Two referees of v19 (69478da) propose that zero-mean roundoff noise in the modes that vary along x carries a Reynolds
stress ⟨δu_x δu_y⟩ whose projection on the wave acts as an excess decay rate (an eddy viscosity). It fits what the
records show: no loss on 1 × N nodes, a loss with synthetic noise (v15.2 block Q), growth with the noise in x-dependent
modes, and a loss that accrues at a nearly constant rate. They also note that the v19 stability controls test growth of
a one-off seed, not weak damping, and that the seed-only energy stops decaying after about two decay times.

Seen before this registration (stage 0, `notes/v20-loss-records.md`; disclosed, not used as criteria): on 24 × 24 at
U = U_0y = 0.08, BF16, fully 16-bit, the pooled loss at 2 − ω = 0.014, 0.0203, 0.030, 0.0501 gives an exponent in ν of
−1.77 ± 0.09 (χ² 3.5 on 2); with the 0.010 point added, −1.99 ± 0.07 with χ² 15.6 on 3. The mixed-precision loss at
0.0203 pooled over v15.1 B and G is 0.29 ± 0.08 %, 0.28 ± 0.08 of the fully 16-bit loss.

## 2. Amplitude equation with the stress (prediction without a fitted constant)

Write u = u_ref + δu for a run and its double-precision companion. Average the x momentum over x. The linear terms in
δu that depend on x average out, and the pressure gradient along x has zero x mean, so for the mean ⟨j_x⟩_x(y)

  ∂_t ⟨j_x⟩_x = (linear terms of the companion's operator) − ∂_y R(y),  R(y) = ⟨δu_x δu_y⟩_x

to second order in δu, R being the nonlinear part ρ u_x u_y of the equilibrium momentum flux. Split R into its
x-dependent part ⟨δu'_x δu'_y⟩_x (δu' = δu minus its x mean) and the x-independent part (product of the x means).
Project on the wave, c = (2/N) Σ_y ⟨u_x⟩_x e^{−iky}; one lattice step turns ∂_y into the factor i sin k. The companion
obeys the same linear operator, so the ratio c/c_ref changes only through the stress:

  d(c/c_ref)/dt = −i sin(k) S(t)/c_ref(t),  S = (2/N) Σ_y R(y) e^{−iky}.

The loss is measured on the velocity u = j/ρ. To second order its wave mode differs from that of j/ρ_0 by
K = (2/N) Σ_y ⟨δρ δu_x⟩_x e^{−iky} (δρ the relative density difference). The predicted loss after time T is

  L_pred = −100 Re⟨ −i sin(k) ∫_0^T S/c_ref dt − [K/c_ref]_0^T ⟩  (percent),

with the mean over replicas, the integral by the trapezoid rule over samples every 8 steps (`EVERY`), and no fitted
constant. Self-test (double precision, 16 × 16, a deterministic x-dependent perturbation of ±0.2 % of U, 200 steps, the
odd orders cancelled by the mean of ±): measured / predicted change of c/c_ref = 1.035 + 0.001i.

## 3. Design (`specs()` in the driver)

| block | lattice | 2 − ω | U | U_0y | schemes | replicas | decay times | purpose |
|---|---|---|---|---|---|---|---|---|
| M | 24 × 24 | 0.0203 | 0.08 | 0.08 | 16, mix | 32 | 1 | main condition (that of v15.1 G, H and v15.2 Q) |
| M | 38 × 38 | 0.0100 | 0.08 | 0.08 | 16, mix | 32 | 1 | second condition |
| U | 24 × 24 | 0.0100 | 0.04 | 0.08 | 16, mix | 32 | 1 | away from the divergence, U k/(2 − ω) = 1.05 |
| S | 24 × 24 | 0.0100 | 0.08 | 0.08 | seed only | 8 | 6 | late seed-only energy, near the divergence |
| S | 24 × 24 | 0.0203 | 0.08 | 0 | seed only | 8 | 6 | late seed-only energy, near-neutral at rest |

The second condition is where the K e_f² law does not carry over between the schemes (v17 N: loss / e_f² differs
by a factor 2.2–2.6 between them at 2 − ω = 0.010) and where the loss is largest and stable (U k/(2 − ω) = 1.32, below
24 × 24 at 0.010). The stress, unlike e_f², weighs the noise by its correlation with the wave's shear, so a law that
holds where e_f² fails tests transfer.

BF16, increment-form MRT with every rate ω, SR, the correction of mass and momentum. The stress runs record the
measured dA and θ at 20 marks per decay time, so that L and L_pred come from the same replicas. Cost: 4.5 core-hours
(2.5 µs per node, step and replica, × 1.25 for the stress; 0.8 µs for the double-precision seed runs). Run host B,
CPU only, `nice -n 19`, at most 6 workers (4 if the load exceeds 14), kernels warmed in a separate step.

## 4. Criterion M (the stress)

Per stress run, the ratio P/L of the predicted to the measured mean loss (both with the real-part estimator):

- if L is resolved (z ≥ 3): "consistent" if P/L ∈ [0.67, 1.5]; "excluded" if P/L < 0.33 or > 3 (or of the opposite
  sign); otherwise "partial";
- if L is not resolved: "consistent" if |P − L| ≤ 2 s.e. of the paired difference over the replicas; otherwise "partial".

Verdict: **named** if all four M runs are consistent; **excluded** if the fully 16-bit run at the main condition is
excluded; otherwise **partial**. Reported, no verdict: the shares of the x-dependent stress, the x-independent stress
and the kinematic term, the correlation of predicted and measured deviation over the replicas, and the U runs.

## 5. Criterion on the existing spectral records (computed after this registration is pushed)

BF16 N × N arms of v15.1 (blocks A, B, with the correction of mass and momentum) and v17 (block N), increment-form MRT,
SR, U = 0.08, one decay time complete. Per arm X = λ ∫_0^T e2d dt (e2d: energy of the x-dependent part of the difference
over the companion's wave energy, mean over the replicas, trapezoid over the 21 marks) and K2 = L/X. Over the arms with a
resolved loss (z ≥ 3), the loss **tracks** the energy of the x-dependent modes if max K2 / min K2 ≤ 4 and the geometric
mean of K2(16)/K2(mix) over the pairs where both are resolved lies in [0.67, 1.5]; otherwise it does not. Reported: the
same with eshell, and the spread of K1 = L / erel(T) (the K e_f² law) for comparison.

## 6. Criterion U (the condition near the divergence)

R_U = L(0.010, U = 0.04) / L(0.0203, U = 0.04), the denominator from v15.1 H (24 × 24, U_0y = 0.08, 64 replicas).
It is compared with two values at U = 0.08: the trend of the four-viscosity fit (0.014–0.0501) extrapolated to 0.010,
(ν(0.010)/ν(0.0203))^p, and the measured ratio L(0.010)/L(0.0203), which includes the point near the divergence
(U k/(2 − ω) = 2.09). R_U closer (in log) to the trend: the excess of the 24 × 24, 0.010, U = 0.08 values over the trend
cannot be separated from the nearby instability. R_U closer to the measured ratio: the steepening at 0.010 is not tied to
U k/(2 − ω).

## 7. Block S (the late seed-only energy)

Per run, the energy of the seed-only difference per shell n² = q_x² + q_y² (box units), per component (u_x, u_y,
density), x-dependent and x-independent; over the last third of the run (4–6 decay times) the decay rate of the total
(v19 measure: without the means and the wave mode) and of each component, in units of νk². The plateau component is the
one with the largest share of the late velocity energy. It is **slow** if its rate is below half of 2νn²k² (the decay of a
viscous mode at its shell); then it is a weakly damped mode of the scheme. If it is not slow, the late decay is that of the
viscous modes it occupies and the flattening of the v19 measure is the share of slower shells, not an undamped mode.
Also reported: the share of the excluded wave mode in the late energy (a leak into the v19 measure would show there).

## 8. What the outcomes do to the text

| outcome | text |
|---|---|
| M named | the loss paragraphs of Sec. IV state the mechanism: the Reynolds stress of the zero-mean noise, projected on the wave, acts as an excess decay rate; its evidence (P/L in both schemes and at both conditions, the shares, the spectral criterion); "not established" goes; the abstract's loss sentences shrink to the effect and its cause |
| M partial | one sentence: the stress carries P/L of the loss (range), the rest is not accounted for; "not established" stays |
| M excluded | one sentence: the stress predicts P/L of the loss, so it is excluded as the main cause; "not established" stays |
| spectra track / do not | one clause where the mechanism is discussed |
| U: closer to the trend | the 24 × 24, 0.010, U = 0.08 values leave the ranges (`\vtLossC`, `\vtMixFrac`, `\vtShareC`, `\vtRatC`) and Fig. 5(b); 38 × 38 at 0.010 and the four viscosities on 24 × 24 carry the viscosity dependence |
| U: closer to the measured ratio | the values stay, with one clause that a run at U = 0.04 (U k/(2 − ω) = 1.05) gives the same steepening |
| S slow | "modes that the scheme damps" is restated: one component (named, with its rate) decays more slowly than its viscous rate; the v19 controls are described as a test of growth only |
| S not slow | the v19 controls are described as a test of growth only; one clause gives the late decay rate and the shells that carry it |

A criterion that fails is named where its result is used.

## 9. Times

- Self-test (`v20_runs.py selftest`, locally, 2026-11-20): see section 2; a stress run and a seed run return finite records.
- Registration pushed: see `notes/registrations.md`.
