# v13 counter: attacks on H3 (registration, committed before any run)

H3 (as relayed): "In fully rounded LBM, round-off makes the conserved mean flow random-walk; the walk advects the flow
structures (a random Galilean boost), so the dominant low-viscosity failure at finite amplitude is a phase diffusion
growing as t^{3/2}, not an amplitude error; its rate has a part that no choice of collision removes."

This note is the adversary's registration: for each attack, what H3 predicts, what I expect if it is wrong, the design,
and the deciding criterion.  Code `scripts/v13_counter.py` (kernel `_lat`: the std / proj / TRT collisions of
`v11_controls._colx` on N_x x N_y nodes, optional half-way bounce-back walls in y and a body force; bit-identical to
`_colx` for N_x = 1 under SR / RNE / RZ, and to `lbmlp.fast` for 2D RNE std with and without walls — `selftest`, run
on host B before registration).  Records `results/v13c_runs.jsonl.gz`, `results/v13c_kicks.jsonl.gz`.

## Common definitions

* Corner (the M5 failing cell): BF16, U = 0.08 (r = U/eps = 20.48), shear wave u_x = U sin(k y), points
  (chi, N_y, omega) = (0.01, 66, 1.95), (0.03, 38, 1.95), (0.1, 13, 1.98); collisions std/bgk and proj/bgk (proj is the
  momentum-conserving reference; std/l4 in G).  Every node dithered independently; each replica has an fp64 companion
  from the identical state (same stored coefficients).
* theta = k Y, the phase shift of the tracked Fourier coefficient of u_x (SR vs companion); theta_walk = k times the
  time integral of the mean u_y of (SR − companion) — the shift the k = 0 walk alone implies.
* beta_sin, beta_mod: window [0.2, 1] decay-time rate / companion rate − 1 of the fixed-shape projection and of the
  modulus of the Fourier coefficient (as M5).
* Error energies of delta u = u_SR − u_companion at 0.1, 0.25, 0.5, 1 (2, 3) decay times: E_tot (node mean of
  |delta u|^2), E_k0 (mean flow), and for the tracked modes the exact split |c_SR − c_64|^2 / 2 = E_amp + E_ph with
  E_amp = (|c_SR| − |c_64|)^2 / 2, E_ph = |c_SR||c_64| (1 − cos theta); E_rest = E_tot − E_k0 − E_amp − E_ph.
* Scaling that I expect if nodes kick independently (derived here, not measured yet): Var(J_y) per step ∝ N_x N_y
  eps^2 U^2 A(t)^2, so theta^2 ∝ eps^2 U^2 N_y^2 T^3 / (N_x N_y) and the amplitude variance ∝ eps^2 / (N_x N_y):
  the ratio E_ph / E_amp does not depend on N_x, both fall as 1/N_x; the ratio grows as (U / (nu k))^2, the wave
  Reynolds number squared, and does not depend on eps at fixed physics.

## Attacks, ranked by the damage of a hit (run in this order after the short checks)

**E. Rounding mode (damage: H3 would be a statement about SR only).**  H3 says "fully rounded LBM".  If wrong: under
RtN (what hardware does) and RZ there is no walk at the corner; the wave stagnates (beta ≈ −1, the known RtN lock at
chi ≪ 1) or drifts deterministically.  Design: corner, N_x = 1, std and proj, rne / rz / sr, 32 replicas, 1 decay
time.  Criterion: "H3 does not hold for mode M" if at >= 2 of 3 points (std): theta_rms(1) < 0.1 or theta_rms(1) <
0.3 x SR's, and |mean beta_mod| > 0.3 (the failure is an amplitude error).  If instead theta_rms(1) >= 0.3 with a
replica mean of theta at |z| > 3, H3 is extended (deterministic drift, ∝ t^2), and I report it as such.

**C. A reference frame (damage: H3 confined to directions with conserved momentum).**  (C1) Walls: channel of width
N_y / 2 (half-way bounce-back), u_x = U sin(pi (y + 1/2) / N_ch), same omega and decay rate; no conserved J_y, no
uniform cross-flow.  H3 has nothing to act on; if the failure persists in the channel it is not H3's mechanism.
Design: corner points, r = 20.48 and 2.56, std and proj, 64 replicas, plus the periodic column at the same (chi,
omega, U) as control.  Criterion: the variance law holds in the channel if sd(beta_sin, r 20.48) / sd(beta_sin, r
2.56) is in [0.67, 1.5], |z(mean beta_sin)| <= 3 and no replica is lost, at >= 2 of 3 points for std, while the
periodic control fails (ratio > 1.5 or lost replicas or |z| > 3) at the same points.  Then verdict "narrowed to
periodic (momentum-conserving) directions".  (C2) Kolmogorov forcing F_x = nu k^2 U sin(k y) on the periodic column,
3 relaxation times.  The boost is still a symmetry of nothing: the mean J_y still walks (no force has a k = 0 y part),
but the structure is pinned to the forcing; I expect theta ≈ V / (nu k) (V = mean u_y error), so theta_rms ∝ t^{1/2},
not t^{3/2}.  Criterion: log-log slope of theta_rms over [0.5, 3] relaxation times < 0.8 → "pinned"; > 1.2 →
"advected".  Unforced periodic runs over 3 decay times are the paired control.

**A. Lattice width (damage: H3 an artefact of N_x = 1 in practice).**  Corner points, N_x = 1, 4, 16, N_y (square),
std and proj, 64 / 32 replicas; plus a square 94 x 94 at chi 0.01, omega 1.9 (16 replicas) and FP16 square 107 x 107
at chi 0.03 with U = 20.48 eps (0.01) and U = 0.08 (std, 16 replicas).  H3 survives if the walk does not average
(slope of ln theta_rms against ln N_x >= −0.3).  If wrong: slope ≈ −0.5 (in [−0.65, −0.35]); then I report the
square-lattice theta_rms and N_x* where the extrapolated theta_rms(1) = 0.1, and whether beta_sin is back in the band
of beta_mod there (|mean beta_sin − mean beta_mod| < 2 sd/sqrt(R)).  Independently: E_ph / E_amp against N_x (expected
flat) and E_rest / E_tot (expected to grow with N_x: broadband noise not averaged away).

**D. Triviality of the irreducible part (damage: "no collision removes it" = the 16-bit store).**  Single steps
(2048 draws) from the corner state at 0.2 decay times, N_y 66, omega 1.95 and 1.7; fp16 / bf16 / fp32, U = 0.01,
0.04, 0.08 and r = 20.48 in each format; std/bgk, proj/bgk, irb/bgk, std/l4; operation-group masks of `_colx` (7 all,
4 store only, 3 no store, 1 equilibrium only, 2 relaxation only); store floor = sum c_iy^2 ulp(G_i)^2 / 6.  H3's
irreducible part is trivial if, for proj and irb at every format and U: D_y(7) / floor_y in [0.6, 1.6], D_y(4) / D_y(7)
>= 0.6, D_y(7) / U^2 constant within 30 % over U, and D_y in eps^2 units within 30 % across formats at fixed U
(absolute ∝ eps^2).  If D_y(3) (no store) carries > 40 % for proj, the irreducible part is not the store.

**G. Is it t^{3/2}?  (damage: "phase diffusion ∝ t^{3/2}" wrong after the first decay time.)**  The kick variance
∝ A(t)^2 decays, so V saturates at ∫D and Y grows ballistically: local slope of theta_rms 1.5 early, 1.0 late.  Design:
corner, N_x = 1, std/bgk, proj/bgk, std/l4, 3 decay times, 64 replicas; N_x = 16 std.  Criterion: slope of
ln theta_rms over [1, 3] decay times <= 1.2 and V_rms(3) / V_rms(1) <= 1.25 → "t^{3/2} only while the wave is
young; displacement ∝ t after"; slope over [0.05, 0.3] in [1.3, 1.7] confirms the early law.  I also report the
residual mean-flow error V_rms relative to the remaining signal U A(t) at 1, 2, 3 decay times.

**B. An observable a user cares about (damage: H3 a nuisance of one diagnostic).**  From the A / C / G / F records, no
extra runs: E_ph, E_amp, E_k0, E_rest as fractions of E_tot at 1 decay time, and the displacement Y in lattice
spacings per decay time.  H3's "dominant failure is phase" holds pointwise if E_ph > E_amp and E_ph > E_rest; it is
"a diagnostic nuisance" if E_ph < 0.2 E_tot at every corner point on the square lattices.

**F. Other flows (damage: H3 specific to the plane shear wave).**  Taylor–Green vortex on N x N (chi 0.03 N 38, chi 0.1
N 21, BF16, U = 0.08, std and proj, 32 replicas): walk in both directions; criterion E_ph >= E_amp (H3 extends) vs
E_ph < 0.3 E_amp (falsified for TGV), at 1 decay time.  Background cross-flow U0y = 0.02, 0.08 on the column (chi
0.03): does the walk rate grow with the state (H3 says it scales with the populations): D_y from runs and single
steps against U0y = 0.

**H. TRT Lambda = 1/4 residual (from the records, no run).**  From `results/v13_m5.jsonl.gz`: if std/l4 keeps a
beta_mod excess (|z| > 3 or sd ratio > 1.25) at points where the walk-implied theta < 0.1 (r = 2.56), the residual is
not H3's mechanism.  In G, std/l4 at N_x = 1 over 3 decay times shows whether its excess grows with theta.

Dropped: a second Fourier mode (the state dependence is tested more directly by the background flow and the U scan of
D); RZ in 2D (E answers the mode question on the column; 2D adds cost, not a new mechanism).

## Budget and order

Model cost (host B, measured: SR 1.7 µs, fp64 companion 0.06 µs per node-step; proj x 1.5): E 0.3, C 1.6, kicks < 0.5,
G 2.4, F 0.6, A 26 core-h (FP16 square 13.5 of it, last).  Total ≈ 31 core-h; cap 90.  Order: selftest (done) → kicks
+ E + C → G + F → A (BF16) → A (FP16).  One tsp job at a time, --jobs 6, load checked before each submission.
