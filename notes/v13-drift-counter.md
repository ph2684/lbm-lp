# v13 counter: attacks on H3 (results)

## E. Rounding modes

Design as registered: the three corner points (BF16, U 0.08, N_x 1), std and proj, RNE / RZ / SR, 32 replicas, 1
decay time.  Table `results/v13c_E.md`.

| chi, N_y, omega | coll | theta_rms(1) RNE / RZ / SR | theta_walk_rms(1) RNE / RZ / SR | rms dJ_y(1) (eps) RNE / RZ / SR | mean beta_mod RNE / RZ / SR |
|---|---|---|---|---|---|
| 0.01, 66, 1.95 | std | 10.9 / (33.6) / 1.95 | 10.9 / 0.008 / 1.93 | 4020 / 1.9 / 728 | −0.57 / −1.01 / −0.03 |
| 0.01, 66, 1.95 | proj | 0.39 / (0.29) / 0.45 | 0.37 / 0.008 / 0.45 | 122 / 1.9 / 161 | 0.067 / 75.8 / −0.004 |
| 0.03, 38, 1.95 | std | 8.54 / (18) / 1.04 | 8.61 / 0.006 / 1.00 | 4130 / 1.5 / 363 | −0.89 / 0.79 / 0.055 |
| 0.03, 38, 1.95 | proj | 0.19 / (0.11) / 0.22 | 0.18 / 0.006 / 0.22 | 59 / 1.5 / 77 | 0.027 / 24.8 / 0.001 |
| 0.1, 13, 1.98 | std | 1.24 / (27.5) / 0.78 | 1.34 / 0.008 / 0.76 | 223 / 0.8 / 115 | −0.34 / 69.4 / −0.03 |
| 0.1, 13, 1.98 | proj | 0.16 / (0.18) / 0.20 | 0.16 / 0.010 / 0.20 | 26 / 0.8 / 28 | −0.049 / 7.39 / 0.008 |

RZ theta in parentheses: the RZ wave has decayed by e^{−8} to e^{−77} (std: all 32 replicas lost to the sin estimator),
so its phase is noise; the walk-implied theta_walk is the meaningful number.

* **RtN: H3 is not SR-specific — it holds, and is stronger, under RtN.**  The k = 0 cross-flow moves under RtN as much
  as under SR for proj (rms J_y 0.75–0.92 x SR) and 2–11 times more for std (theta 1.2–10.9 rad vs 0.8–2.0); theta
  equals theta_walk within 8 %, so it is the walk that shifts the wave.  It is not a deterministic drift: the replica
  mean of theta is at |z| <= 1.4 everywhere (registered extension test: not met), so under RtN the (deterministic)
  rounding of different dithered states acts as a random walk across replicas; for std the rms J_y grows faster than a
  walk (slope of ln rms J_y on [0.1, 1] decay times 0.40–1.07 vs 0.25–0.40 under SR) while the wave stalls (mean beta_mod
  −0.34 to −0.89).  Registered criterion for "H3 does not hold for RtN" (theta_rms(1) < 0.1 or < 0.3 x SR, and
  |mean beta_mod| > 0.3): not met at any point.
* **RZ: no walk; H3 does not hold.**  The k = 0 cross-flow of (RZ − companion) stays at its initial dither value (rms
  0.8–1.9 eps, constant in time; theta_walk 0.006–0.010 = 0.004–0.05 x SR), and the failure is an amplitude error
  (mean beta_mod 7.4–76, i.e. 8–77 times too fast a decay, or std/bgk lost entirely).  The registered criterion is met
  on the walk measure at 3 / 3 points for both collisions; on the literal theta_rms it is not evaluable (phase of a wave
  decayed to e^{−8}…e^{−77}).

## C. A reference frame

**C1 walls.**  Channel of N_y / 2 nodes between half-way bounce-back walls, the slowest mode u_x = U sin(pi (y + 1/2) /
N_ch), the same omega and decay rate as the periodic column; 64 replicas, r = 20.48 and 2.56.  Table `results/v13c_C.md`.

| chi | coll | channel: sd ratio r20.48/r2.56, z, lost | periodic: sd ratio (sin), z, lost | periodic: sd ratio (mod) |
|---|---|---|---|---|
| 0.01 | std | 0.97, 1.6, 0 | 2.18, 5.1, 33 | 0.90 |
| 0.01 | proj | 1.06, 0.8, 0 | 6.32, 6.9, 0 | 0.99 |
| 0.03 | std | 1.01, 0.1, 0 | 2.65, 6.3, 6 | 1.04 |
| 0.03 | proj | 0.75, −1.4, 0 | 2.72, 3.9, 0 | 1.12 |
| 0.1 | std | 0.82, −0.6, 0 | 2.00, 5.6, 2 | 1.09 |
| 0.1 | proj | 0.98, 0.3, 0 | 1.82, 4.7, 0 | 0.97 |

**Verdict: falsified for wall-bounded flow; H3 narrowed to periodic directions.**  Registered test: the variance law
holds in the channel at 6 / 6 (std 3 / 3, proj 3 / 3), and fails in the periodic control at the same (chi, omega, U) at
6 / 6.  The channel has no conserved cross-flow (walls) and no conserved streamwise flow (wall friction damps it at the
rate of the wave), so there is nothing to walk; the sin-projected amplitude estimator — which fails by 2–6x in the
periodic column — is in the law.  (chi 0.1: the channel has only 6 nodes, the weakest of the three.)

**C2 Kolmogorov forcing** (periodic column, F_x = nu k^2 U sin(k y), U 0.08, 3 relaxation times; unforced periodic runs
over 3 decay times as control).

| chi | coll | theta_rms(3) forced / unforced | slope of theta_rms on [0.5, 3] forced / unforced | V/(nu k) rms at 3 | rms(theta − arctan(V/(nu k))) at 3 | V_rms / U at 3, forced / unforced |
|---|---|---|---|---|---|---|
| 0.01 | std | 13.7 / 10.7 | 1.41 / 1.30 | 7.98 | 12.7 | 0.041 / 0.024 |
| 0.01 | proj | 1.40 / 1.69 | 1.11 / 1.27 | 1.76 | 0.88 | 0.009 / 0.0035 |
| 0.03 | std | 5.11 / 4.70 | 1.55 / 1.31 | 3.95 | 4.37 | 0.035 / 0.017 |
| 0.03 | proj | 0.56 / 0.86 | 1.03 / 1.29 | 0.80 | 0.22 | 0.007 / 0.0029 |
| 0.1 | std | 3.10 / 3.47 | 1.34 / 1.25 | 3.09 | 2.44 | 0.031 / 0.014 |
| 0.1 | proj | 0.59 / 0.75 | 1.00 / 1.17 | 0.84 | 0.23 | 0.009 / 0.0030 |

Registered: slope < 0.8 pinned, > 1.2 advected.  std: advected at 3 / 3 (1.34–1.55); proj: inconclusive at 3 / 3
(0.99–1.11).  **Verdict: H3 survives forcing, with a boundary I did not register.**  The forcing does not stop the walk
(the mean cross-flow error grows without the decay of the unforced case: V_rms/U 0.7–4 % at 3 relaxation times, 2–3x
the unforced value, since the forced wave keeps its amplitude and therefore its kick rate).  Post hoc: the structure is
pinned at the linear-response lag theta = arctan(V/(nu k)) (rms deviation 0.22–0.23 rad at 3, correlation 0.93) where the
drift Péclet number V/(nu k) < 1 (proj, chi 0.03 and 0.1), and slips — theta grows past pi/2 without bound — where it is
> 1 (std at every point, proj at chi 0.01).  So a fixed forcing pattern does not supply a reference frame against a
walk faster than nu k; my registered expectation (pinned, t^{1/2}) was wrong for std.

## D. Is the irreducible part trivial?  (single steps, no long run)

Design as registered: the column (N_y 66) at 0.2 decay times, omega 1.95 and 1.7, 2048 single steps per case,
fp16 / bf16 / fp32, U 0.01 / 0.04 / 0.08 and U = 20.48 eps in fp16 and fp32, std/bgk, proj/bgk, irb/bgk, std/l4,
operation-group masks of `_colx`.  Table `results/v13c_D.md` (84 cases).

| collision | D_y / U^2 (eps^2, column) | D_y / store floor | store only / all | no store / all | equilibrium only / all |
|---|---|---|---|---|---|
| proj/bgk | 269–288 | 0.97–1.06 | 0.91–1.06 | 0.02–0.03 | < 1e-17 |
| irb/bgk | 263–298 | 0.97–1.09 | 0.92–1.14 | 0.01 | < 1e-17 |
| std/bgk (omega 1.95) | 3870–4510 | 14.5–16.4 | 0.06–0.08 | 0.88–1.00 | 0.88–1.00 |
| std/bgk (omega 1.7) | 3180–3430 | 11.9–12.9 | 0.07–0.09 | 0.84–1.01 | 0.87–0.96 |
| std/l4 (omega 1.95) | 233–351 | 0.86–1.32 | 0.72–1.18 | 0.02–0.24 | 0.01 |

Ranges run over all three formats and all U (fp32 down to U = 1.2e-6).  Every registered condition holds for proj and
irb: D_y / floor in [0.6, 1.6] (0.97–1.09), store-only / all >= 0.6 (>= 0.91), D_y / U^2 constant over U within
30 % (±7 %), and D_y in eps^2 units the same in fp16, bf16 and fp32 at fixed U (±7 %), i.e. the absolute rate is
∝ eps^2 U^2.  **Verdict: H3's "part that no collision removes" is the stochastic rounding of the nine stored
populations, variance sum_i c_iy^2 ulp(G_i)^2 / 6 per node and step, measured to within 10 %; the U^2 law is relative
precision of the shifted storage (ulp(G_i) ∝ |G_i| ∝ U).**  It is trivial in the registered sense — any 16-bit store
of the populations does it — though not small: it is what remains of the walk for every conserving collision.  std/bgk
adds 11–15 times the floor through the rounded equilibrium written back into the momentum (mask 1 alone gives 87–100 %
of its D_y), as known from v12/v13.  State dependence (F): a uniform cross-flow U0y = 0.02 / 0.08 under the U = 0.08
wave multiplies the proj rate by 2.75 / 35 (still at the floor, 1.04 / 0.98) and the std rate by 10 / 163; the rate is
set by the population magnitudes, so any mean flow already present makes the walk faster.

## H. The TRT Lambda = 1/4 residual (records of v13 M5, no run)

From `results/v13_m5.jsonl.gz` with the M5 walk-implied theta: std/l4 at r = 2.56, where theta = 0.01–0.10 (no
measurable phase drift), still has sd(beta_mod) / predicted 1.32–1.69 at omega 1.9–1.98 on the chi 0.01 / 0.03 lines
(1.07–1.23 elsewhere); std/bgk at the same points 0.80–1.11.  The large mean excess (z 6.3, 8.1) is at r = 20.48,
omega 1.98, where theta = 1.0–1.3.  **Verdict: the residual has two parts; the sd excess is not H3's mechanism (present
without a walk, as the M3 single-step underprediction at small chi), the mean excess goes with a large walk.**

## G. Is it t^{3/2}?  (3 decay times, BF16, U 0.08)

Design as registered (64 replicas, N_x = 1; 32 at N_x = 16); the unforced 3-decay-time periodic controls of C (salt
"long", independent streams) are a second sample of proj/bgk and std/bgk.  Table: `results/v13c_G.md`; figure
`results/fig_v13c_G.png` (theta_rms against t, log-log).

| chi | coll | theta_rms(1) | theta_rms(3) | ratio (model 3.88) | slope [0.05, 0.3] | slope [1, 3] (reg. <= 1.2) | V(3)/V(1) (reg. <= 1.25) | V_rms / (U A) at 3 |
|---|---|---|---|---|---|---|---|---|
| 0.01 | proj/bgk | 0.43, 0.52 | 1.69, 2.15 | 3.92, 4.15 | 1.26, 1.42 | 1.24, 1.28 | 1.12, 1.10 | 0.070, 0.089 |
| 0.01 | std/bgk | 2.66, 2.42 | 10.7, 9.9 | 4.02, 4.09 | 1.44, 1.36 | 1.27, 1.28 | 1.25, 1.14 | 0.49, 0.42 |
| 0.01 | std/l4 | 0.66 | 2.33 | 3.51 | 1.46 | 1.13 | 0.95 | 0.088 |
| 0.03 | proj/bgk | 0.21, 0.22 | 0.86, 0.94 | 4.04, 4.19 | 1.43, 1.31 | 1.25, 1.29 | 1.10, 1.12 | 0.059, 0.067 |
| 0.03 | std/bgk | 1.14, 1.02 | 4.70, 4.48 | 4.12, 4.39 | 1.28, 1.08 | 1.28, 1.31 | 1.13, 1.22 | 0.35, 0.35 |
| 0.03 | std/l4 | 0.30 | 1.02 | 3.45 | 1.46 | 1.12 | 1.04 | 0.070 |
| 0.1 | proj/bgk | 0.21, 0.21 | 0.75, 0.77 | 3.57, 3.65 | 1.34, 1.42 | 1.17, 1.18 | 1.06, 1.07 | 0.060, 0.061 |
| 0.1 | std/bgk | 0.91, 0.72 | 3.47, 2.72 | 3.83, 3.77 | 1.12, 1.01 | 1.23, 1.22 | 1.13, 1.18 | 0.28, 0.22 |
| 0.1 | std/l4 | 0.98 | 3.66 | 3.73 | 1.51 | 1.20 | 1.07 | 0.29 |
| 0.01 | std/bgk, N_x 16 | 0.53 | 2.04 | 3.86 | 1.38 | 1.20 | 1.01 | 0.083 |
| 0.03 | std/bgk, N_x 16 | 0.25 | 0.96 | 3.82 | 0.95 | 1.22 | 1.03 | 0.064 |

(pairs: C control, G run.)  The registered criterion (slope [1, 3] <= 1.2 and V(3)/V(1) <= 1.25) holds in 6 of 17
rows (proj at chi 0.1, std/l4 at all three points, N_x 16 at chi 0.01); the slope is 1.22–1.31 in the other 11.  The V
condition holds in 17 of 17: V(3)/V(1) = 0.95–1.25 (the decaying-rate model gives 1.07), so the mean-flow error has
saturated by one decay time.  The early slope [0.05, 0.3] is in [1.3, 1.7] in 12 of 17 rows; the misses are std/bgk
(0.95–1.28).  N_x 16 at chi 0.1 (N_y 13) is excluded: the wave is destroyed at 0.25–0.5 decay times (E_rest > 0.99
E_tot at 1, signal / error energy 0.008), theta is uniformly distributed (rms 1.82 = pi / sqrt 3); see F and S.

**Verdict: the attack misses on its registered criterion, but for a reason that does not save the t^{3/2} law.**  The
mean-flow error stops growing after one decay time (V(3)/V(1) <= 1.25 everywhere), so the displacement is ballistic,
Y ≈ V T, and the t^{3/2} law holds only while the wave is young.  The registered slope bound was too tight for a
window that starts at one decay time: the decaying-rate model, with no free parameter, gives a slope of 1.23 on
[1, 3] and theta(3)/theta(1) = 3.88; measured 1.12–1.31 and 3.45–4.39 (proj 3.57–4.19).  So t^{3/2} is a transient
and the long-time law is t^1 with a rate fixed in the first decay time; in this window the two are hard to tell apart
by the slope alone.  What does matter for a user: at 3 decay times the mean-flow error is 22–49 % of the remaining
wave amplitude for std/bgk (6–9 % for proj and std/l4).

## F. Other flows (BF16, U 0.08, 1 decay time)

Table: `results/v13c_F.md`.  TGV: 32 replicas; theta is the y shift of the two tracked modes (k(x + y), k(x − y)).
Cross-flow: shear column chi 0.03, N_y 38, std, 64 replicas (beta_sin is undefined there: the fixed-shape projection
does not follow a wave that the background carries, so "lost" counts that, not lost waves).

| flow | chi | coll | theta_rms | mean beta_mod | E_ph/E | E_amp/E | E_k0/E | E_rest/E | E_tot growth 0.25 → 1 |
|---|---|---|---|---|---|---|---|---|---|
| TGV 38² | 0.03 | proj | 2.52 | 3.61 | 0.047 | 0.170 | 0.000 | 0.78 | × 125 |
| TGV 38² | 0.03 | std | 4.10 | 4.02 | 0.025 | 0.155 | 0.001 | 0.82 | × 4.5 |
| TGV 21² | 0.1 | proj | 0.061 | 0.020 | 0.058 | 0.012 | 0.001 | 0.93 | × 10 |
| TGV 21² | 0.1 | std | 0.47 | 0.65 | 0.106 | 0.095 | 0.002 | 0.80 | × 6.8 |
| shear, U0y 0.02 | 0.03 | std | 3.16 | −0.010 | 0.90 | 0.017 | 0.053 | 0.034 | |
| shear, U0y 0.08 | 0.03 | std | 13.1 | 0.090 | 0.60 | 0.013 | 0.152 | 0.24 | |

TGV at chi 0.03: E_ph < 0.3 E_amp for both collisions, the registered falsification; at chi 0.1 E_ph >= E_amp for
both (H3 "extends" by the registered wording), but E_rest is 0.80–0.93 of the error at every TGV point, so the
pointwise claim "the dominant failure is a phase" fails for the TGV everywhere I ran it.  At chi 0.03 the error energy
grows by × 16 between 0.25 and 0.5 decay times for proj (exponential, broadband) and the modulus decays 4–5 times too
fast (beta_mod 2.2–4.9 over replicas): the vortex is destroyed, not shifted.  The mean flow walks (E_k0 is
negligible because the walk is spread over 38² nodes) but nothing in the TGV is carried far by it before the broadband
error takes over.

Cross-flow: the walk variance per step is 214 and 3010 eps² against 15–21 at U0y = 0 (× 12 and × 170; single-step
kicks of D: × 10 and × 163), and theta_rms grows × 3 and × 12 accordingly (1.02–1.14 at U0y = 0).  E_ph is still the
largest part (0.90, 0.60).  So the walk rate is set by the state, as D says; a flow that already carries a mean
cross-flow walks faster.

**Verdict (TGV): H3 does not extend to the Taylor–Green vortex: the failure there is a broadband error that grows
exponentially, with E_ph 3–11 % of the error.**  Block S (below) shows that the growth is the hydrodynamic instability of
the vortex seeded by round-off.  Cross-flow: H3 extends, with a rate that grows
with the background (× 12 at U0y = U / 4).

## A. Lattice width (BF16, U 0.08, 1 decay time)

Design as registered (64 replicas at N_x <= 4, 32 above, 16 at 94 x 94).  Table and fits: `results/v13c_A.md`;
figure `results/fig_v13c_A.png` (theta_rms against N_x).  The FP16 square lattices (A16) and the RtN widths (E2) are
below when they land.

| chi | N_y | coll | theta_rms at N_x = 1, 4, 16, N_y | a (theta ∝ N_x^a) | N_x* (theta = 0.1) | square: theta model / measured | square: z(sin − mod) | E_rest/E at 1 → square |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 13 | proj | 0.209, 0.111, –, 0.062 | −0.47 | 5 | 0.049 / 0.062 | 1.69 | 0.018 → 0.39 |
| 0.1 | 13 | std | 0.713, 0.421, –, 0.229 | −0.44 | 92 | | 2.16 | 0.033 → 0.46 |
| 0.03 | 38 | proj | 0.223, 0.104, 0.046, 0.034 | −0.53 | 4 | 0.034 / 0.034 | 0.86 | 0.013 → 0.32 |
| 0.03 | 38 | std | 1.02, 0.593, 0.253, 0.171 | −0.51 | 111 | | 2.26 | 0.026 → 0.44 |
| 0.01 | 66 | proj | 0.519, 0.266, 0.141, 0.059 | −0.52 | 26 | 0.059 / 0.059 | 2.81 | 0.004 → 0.15 |
| 0.01 | 66 | std | 2.42, 1.16, 0.530, 0.341 | −0.48 | 706 | | 7.87 | 0.024 → 0.25 |
| 0.01 | 94 (ω 1.9) | proj | square only: 0.031 | | | 0.029 / 0.031 | 0.93 | 0.24 |
| 0.01 | 94 (ω 1.9) | std | square only: 0.137 | | | | 2.44 | 0.45 |

The slope a is −0.44 to −0.53 in 6 of 6 fits, inside the registered "averages" band [−0.65, −0.35]: the walk is the
sum of independent node kicks and its phase shrinks as 1/sqrt(N_x).  The square-lattice proj value is predicted by the
walk model with the single-step rate of D (d = 6.2 eps² U² per node and step, no fit to any run):
theta = eps Re sqrt(d I) / (1421 sqrt(nu)), Re = U N / nu, gives 0.034, 0.059, 0.029 against 0.034, 0.059, 0.031
(0.049 vs 0.062 at omega 1.98, where d is not measured).  On the square lattices: proj theta_rms is 0.03–0.06 and
beta_sin is back in the band of beta_mod at 3 of 4 points (|z| < 2); std keeps theta_rms 0.14–0.34 at chi <= 0.03 and
beta_sin is outside the band at 4 of 4 (z 2.2–7.9).  E_ph / E_amp has no trend in N_x (std 10–65, proj 67–457), as
expected; E_rest grows from 0.4–3 % at N_x 1 to 15–46 % on the square, so the phase share of the error drops to
0.45–0.84 (it is still the largest single part except std at chi 0.1, 0.45 vs 0.46).  N_x 16 > N_y 13 destroys the
wave for both collisions (E_rest 0.99, error / signal energy 127–135, every replica lost) while the 13 x 13 square
does not: see S.

**Verdict: hit on the magnitude, H3 survives as a mechanism.**  The N_x = 1 column overstates the phase error by
sqrt(N_x) (× 4–8 against the square lattice); on square BF16 lattices at U 0.08 the phase error after one decay time
is 0.03–0.06 rad for the momentum-conserving collision (negligible) and 0.14–0.34 rad for std/bgk (not negligible,
and still the largest part of the error).  The scaling theta ∝ eps Re / sqrt(nu) on the square lattice predicts where
it matters.

FP16 square (A16, std, 107 x 107, chi 0.03, 16 replicas): theta_rms = 0.054 at U 0.08 (scaling from BF16 38²:
0.060) and 0.0059 at U 0.01 (r = 20.48; scaling 0.0075); at U 0.01 E_ph is 10 % of the error (E_rest 74 %).  At FP16 the
phase error on a square lattice is below 0.06 rad after one decay time even for std/bgk at U 0.08.

RtN widths (E2, post hoc, 32 replicas; RtN at N_x 1 is in E):

| chi | coll | theta_rms at N_x 1, 4, 16 | mean (sd) beta_mod at N_x 4, 16 | E_ph / E_amp / E_k0 at N_x 16 (4) |
|---|---|---|---|---|
| 0.03 | proj | 0.186, 0.075, 0.038 | 0.028 (0.009), 0.028 (0.004) | 0.65 / 0.21 / 0.013 |
| 0.03 | std | 8.54, 0.113, 0.113 | 0.13 (0.91), −0.26 (1.61) | 0.001 / 0.089 / 0.89 |
| 0.1 | proj | 0.163, 0.081, – | −0.045 (0.011), – | (0.80 / 0.089 / 0.019) |
| 0.1 | std | 1.24, 0.121, – | 0.029 (1.39), – | (0.024 / 0.75 / 0.14) |

(N_x 16 x 13 is destroyed under RtN as under SR.)  Under RtN the walk averages at least as fast as under SR (proj a ≈
−0.58; std falls × 75 from N_x 1 to 4), and what remains is not a phase: for proj a deterministic decay-rate bias
(beta_mod +2.8 % with sd 0.4–0.9 %, E_amp rising from 2 % to 21 %), for std a replica-to-replica amplitude and mean-flow
error of order one (sd beta_mod 0.9–1.6, E_ph <= 2 %).  This extends E's verdict: H3 is a statement about SR; under RtN
on a 2D lattice the failure is an amplitude / mean-flow error.

## S. Seeded flow instability (post hoc, after F and A)

Added after F and A showed exponential, broadband error growth at TGV 38² and at N_x 16 > N_y 13 (the
deviation is listed below).  Three pairs from the same state, 32 replicas, 1 decay time: run (SR vs fp64, both from
the dithered state; the F / G records), seed (fp64 from the dithered state vs fp64 from the exact state: the initial
BF16-size perturbation alone, no round-off afterwards), exact (SR vs fp64, both from the exact state: round-off after
t = 0 only).  Table: `results/v13c_S.md`; E/E_sig is the error energy over the companion's mode energy.

| case | seed E/E_sig at 0.1 → 1 | growth of the seed | run E/E_sig at 1 | exact E/E_sig at 1 |
|---|---|---|---|---|
| shear 16 x 66, std | 5.6e-8 → 3.9e-6 | × 70 | 0.30 | 0.38 |
| shear 16 x 38, std | 4.8e-8 → 1.9e-6 | × 40 | 0.084 | 0.10 |
| shear 16 x 13, std | 7.5e-7 → 2.2 | × 3e6 | 127 | 2.5 |
| TGV 38², proj / std | 6.6e-7 → 0.11 | × 1.6e5 | 4.6 / 5.5 | 4.7 / 5.2 |
| TGV 21², proj / std | 6.7e-7 → 1.9e-4 | × 290 | 0.10 / 2.2 | 0.14 / 2.3 |

In fp64 alone, a perturbation of the size of one BF16 dither grows by 1e5–3e6 within one decay time at the two
destroyed cases and by 40–300 elsewhere: these two flows are hydrodynamically unstable (the shear wave in a box longer
in x than its wavelength, and the TGV at Re = U/(nu k) ≈ 110), and round-off is only the seed.  Round-off injected at
every step brings the destruction earlier (TGV 38²: 4.6 against 0.11 at one decay time).  The run and exact pairs
agree everywhere (within 30 %, apart from the destroyed shear where both saturate), so the initial dither of the
design plays no part in any result of this work.

**Verdict: the exponential failures of F and A are a physical instability seeded by round-off, not H3's walk and not
an arithmetic failure that a better collision could remove; in an unstable flow they dominate everything else.**

## B. An observable a user cares about (from the A / C / E / F / G / S records, no run)

Table: `results/v13c_B.md` (fractions of E_tot at one decay time, Y in lattice spacings, E/E_sig = error energy over
the wave's energy).  Shear wave, BF16, U 0.08:

| lattice | coll | E_ph/E | E_amp/E | E_k0/E | E_rest/E | sqrt(E/E_sig) | Y_rms (spacings) |
|---|---|---|---|---|---|---|---|
| N_x 1 (3 points) | proj/bgk | 0.95–0.99 | 0.003–0.011 | 0.007–0.025 | 0.004–0.018 | 0.21–0.51 | 0.43–5.5 |
| N_x 1 | std/bgk | 0.75–0.89 | 0.03–0.07 | 0.06–0.19 | 0.02–0.03 | 0.72–1.5 | 1.5–28 |
| N_x 1 | std/l4 | 0.94–0.98 | 0.002–0.007 | 0.005–0.012 | 0.008–0.04 | 0.30–0.88 | 1.8–7.0 |
| square (13², 38², 66², 94²) | proj/bgk | 0.59–0.84 | 0.002–0.009 | 0.004–0.017 | 0.15–0.39 | 0.036–0.080 | 0.13–0.62 |
| square | std/bgk | 0.45–0.72 | 0.011–0.043 | 0.014–0.043 | 0.25–0.46 | 0.19–0.39 | 0.48–3.6 |
| TGV 38², 21² | both | 0.03–0.11 | 0.01–0.17 | < 0.003 | 0.78–0.93 | 0.32–2.4 | – |

On every shear lattice E_ph > E_amp (by × 10–450) and E_ph > E_rest except std/bgk on 13² (0.451 vs 0.463); E_ph >=
0.45 E_tot on every square lattice, so the registered "diagnostic nuisance" outcome (E_ph < 0.2 E_tot on the squares)
does not occur.  The amplitude error, which a decay-rate diagnostic measures, is at most 4 % of the error energy on the
shear wave.  **Verdict: miss for the shear wave: the phase is what a user would see (an rms error of 4–8 % of the
amplitude for proj and 19–39 % for std/bgk on the squares after one decay time, almost all of it a displacement); for
the TGV it is a hit, by F and S.**

## Deviations from the registration

* The registration was committed locally at 12:20, before the first run (12:23), but pushed later (after the change
  of the file names and of the PR); its content was not changed.
* E2 (RtN at N_x 4, 16) and S (seed controls) were added after E and after F / A respectively; both are marked post
  hoc above.  The pinning bound of C2 (theta = arctan(V/(nu k)) while V/(nu k) < 1) is post hoc too.
* The A and G records at N_x = 1 repeat the C runs at r = 20.48 (same seed: the decay-time count is not part of the
  seed), so they are not independent samples; the independent second sample in G is the C control with salt "long".
* The theta table of G unwraps theta along time; for the destroyed N_x 16 x 13 run that adds spurious 2 pi jumps (its
  theta_rms 9.6 is meaningless; it is excluded).  The A fits exclude runs with E_rest > 0.9 E_tot (only N_x 16 x 13).
* The seed tag "V14C" in the code is kept from the first name of this work; it fixes the random streams.
* Channel at chi 0.1 has only 6 nodes across; its verdict rests on the other two points.
* The registered slope bound of G (<= 1.2 on [1, 3]) was below my own model's value (1.23); I report the miss as
  registered and the model comparison separately.

## Core-hours

host B, user CPU time of my tsp jobs: E + C + kicks 2.1 (incl. a failed first attempt 0.1), G + F + A 17.3, S 1.0, A16 + E2
11.5; total 32.0 core-h of the 90 cap.  Local PC: compile checks and the analysis only.

## What is left of H3

With stochastic rounding, round-off makes the conserved mean flow of a periodic direction walk, and the walk displaces
a shear wave: on square BF16 lattices at U 0.08 the phase error after one decay time is 0.03–0.06 rad for a
momentum-conserving collision and 0.14–0.34 rad for std/bgk, still the largest part of the shear-wave error, and the
walk model with the single-step store-floor rate predicts it with no free parameter (theta ∝ eps Re / sqrt(nu)).  The
growth is t^{3/2} during the first decay time and ballistic after, and the part no collision removes is the rounding
of the 16-bit store.

Statements that do not survive:

* "fully rounded": under RZ there is no walk (amplitude failure, beta_mod 7–76); under RtN on 2D lattices the walk
  averages away and the failure is an amplitude / mean-flow error (E, E2).
* "the dominant low-viscosity failure" in general: not in wall-bounded directions (channel: the variance law holds at 6 / 6
  points, C1), not in forced flows while V/(nu k) < 1 (pinned, C2), not in hydrodynamically unstable flows (TGV at Re ≈
  110, shear wave in a box longer than its wavelength: seeded instability, E_ph 0.4–11 %, F, S).
* the magnitude seen on N_x = 1: it falls as N_x^{-1/2} (a = −0.44 to −0.53), × 4–8 smaller on square lattices (A).
* "growing as t^{3/2}" beyond the first decay time: the mean-flow error saturates (V(3)/V(1) = 0.95–1.25) and the
  displacement grows as t (G).
* "a part that no choice of collision removes" as a non-trivial statement: it is the store rounding, D_y = 0.97–1.09 of
  the store floor in every format and at every U (D).
