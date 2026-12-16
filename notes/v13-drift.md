# v13 drift: the phase-diffusion law of the round-off walk (results)

Against the registration `notes/v13-drift-prereg.md` (committed 8ffd789 before any long run).  Reserve material: the
paper is not changed.  Code `scripts/v13_drift.py`, `scripts/v13_drift_analysis.py`, kernel
`scripts/v13_drift_kernel.py` (`_colz`, bit-identical to `_colx` for the coarse masks, `tests/test_v13_drift_colz.py`).
Records `results/v13d_runs.jsonl.gz` (200 runs), predictions `results/v13d_cand.jsonl` (T3, frozen) and
`results/v13d_pred.jsonl`; tables `results/v13d_T1.md`, `v13d_T3.md`, `v13d_T4.md`, `v13d_L5.md` (every point),
`v13d.json`.  Column N_x = 1, D2Q9, shifted int36 populations, SR unless stated.

**The law in one line.**  The SR kicks of the conserved cross-momentum J_y are independent with variance d(s) (eps^2,
sampled from single steps, d ∝ A^2), so the mean flow walks and carries the wave:
Var theta(t) = (k eps / 36 N)^2 sum_{s<=t} d(s) (t - s + 1)^2, i.e. theta_rms(T) = 8.3e-4 sqrt(g_c) eps U N^{3/2}
nu^{-3/2} at one decay time, with g_c ≈ 1 for proj/irb (the store floor d_y ≈ 6.5 N A^2) and ≈ 15 for std.

## T1: the phase measured directly (112 runs, 60 points with predicted theta >= 0.05)

| criterion | registered | result | verdict |
|---|---|---|---|
| 1a beta, beta_mod reproduce M5 | 112 / 112 | 112 / 112 | pass |
| 1b corr(theta, kX), pooled per replica | >= 0.95 | 0.997 | pass |
| 1b rms(theta - kX) <= 0.3 rms theta | >= 80 % | 50 / 60 (83 %) | pass |
| 1c Var theta / (walk + V_perp) in [0.67, 1.5] | >= 80 % | 47 / 60 (78 %) | **fail (narrowly)** |
| 1c Var J_y / sum d in [0.67, 1.5] | >= 80 % of 112 | 96 / 112 (86 %) | pass |
| 1c log-slope of Var kX within 0.4 of predicted | >= 80 % | 59 / 60; measured 2.5–3.2, predicted 2.8–3.1 | pass |
| F1 (corr < 0.8), F2 (slope < 2 at > 50 %) | — | 0.997; 0 / 60 | do not fire |

![T1](../results/fig_v13d_T1.png)

The phase is the integral of the mean flow: Fourier phase and kX agree to 0.997 over 7680 replicas (left), up to
theta = 12 rad.  The 1c failure has two separate, identifiable parts (post hoc split, `v13d_T1.md`): the walk part
(Var kX against the walk law) is 0.96–1.19 for proj, irb and std/l4 but 1.39 (U 0.01) and 1.74 (U 0.08) for std, and
Var J_y / sum d is the same 1.39 / 1.72 — so the advection is right and the single-step d of std is low by a factor
1.7 over a run; the remainder (theta − kX, across-amplitude noise) is 0.30–0.37 of the registered V_perp for every
collision but std/l4, i.e. assuming the across walk equal to the along walk (L3) overstates it threefold.  Without the
std points 38 / 40 are in band.

## T2: the sin estimator (112 runs)

| criterion | registered | result | verdict |
|---|---|---|---|
| sd(beta_sin) / MC sd in [0.8, 1.25] | >= 80 % | 92 / 112 (82 %; std 22 / 28, std/l4 21 / 28) | pass |
| mean within 3 se of MC | >= 80 % | 109 / 112 | pass |
| lost replicas within 3 binomial sd of MC | >= 80 % | 110 / 112 (219 lost vs 172 predicted) | pass |
| F5 beta_mod out of the kappa band (theta >= 0.3) | < 50 % | 4 / 22 | does not fire |

![T2](../results/fig_v13d_T2.png)

The apparent damping (mean beta_sin up to 0.78), its spread and the lost replicas are what a Gaussian phase of the
predicted variance does to a projection; the modulus estimator is unaffected at first order.  The excess losses are
std at U 0.08 (its walk is 1.7x faster than sampled).

## T3: out of sample (42 runs, 21 new points x std, proj, predictions frozen before the runs)

| line | std: measured / predicted | proj: measured / predicted |
|---|---|---|
| U (0.02–0.16, N 38 / 54) | 1.08–1.52 | 0.79–1.08 |
| N (28–80, omega 1.95) | 1.20–1.42 | 0.88–1.12 |
| omega (1.8–1.97, N 38) | 1.16–1.31 | 0.95–1.05 |
| FP16 (N 48–128, omega 1.95 / 1.98) | 1.17–1.35 | 0.88–1.08 |
| within 1.5x, counted pairs (registered >= 80 %) | 37 / 38 (97 %) **pass**; geometric mean 1.10, range 0.79–1.52 | |

![T3](../results/fig_v13d_T3.png)

theta_rms(T) from 0.024 to 3.5 rad over two formats, a factor 8 in U, 3 in N and omega 1.8–1.98 is predicted with no
fitted parameter.  The only miss is std U 0.02 N 38 (1.52).  std sits 1.08–1.52 high everywhere (the same factor
sqrt 1.7 as in T1), proj scatters around 1 (0.79–1.12).  F7 does not fire.

## T4: interventions (6 cells x std, proj) and T5 (RZ, RtN)

| intervention | criterion | result | verdict |
|---|---|---|---|
| (a) remove the walk | theta_rms(T) <= 0.05 at 12 / 12 | proj 0.010–0.019 (6 / 6); std 0.093–0.225 (0 / 6) | **fail** (std) |
| (a) | sin estimator in the kappa band >= 80 % | 12 / 12 (sd ratio 0.93–1.21, \|z\| <= 2.0) | pass; F3 does not fire |
| (b) impose an fp64 + synthetic walk | mean beta_sin within 3 se of the 16-bit run | 12 / 12 | pass; F4 does not fire |
| (b) | theta within 1.5x of the 16-bit run | 10 / 12 (proj 0.94–1.30; std 0.63–0.82) | pass |
| (c) linear equilibrium | Var J_y / sum d in [0.67, 1.5] | 6 / 12 (proj 0.81–1.10; std 1.97–3.51) | **fail** (std) |
| (c) | theta <= 0.2 kX (runs with kX >= 0.1) | 12 / 12 (std theta 0.11–0.21 at kX 0.56–4.3; proj 0.010–0.019 at kX 0.13–1.04) | pass |
| (d) compensated store, proj | theta <= 0.3 x proj's T1 value | 3 / 6 (ratios 0.16, 0.25, 0.26, 0.31, 0.32, 0.42) | **fail** |
| (d) | sin estimator in band | 3 / 6 by the registered test | fail |
| T5 RZ (report only) | — | no walk (rms kX 0.006); proj a deterministic phase offset −0.11 ± 0.02 rad (slope of the mean 0.98, not t^2); std loses the wave (64 / 64) | — |
| T5 RtN (report only) | — | J_y does walk, deterministically per replica: theta = kX, proj 0.14, std 7.2 rad | — |

![T4](../results/fig_v13d_T4.png)

Removing the walk takes proj's theta down 15–50x to 0.01–0.02 and puts the estimator back in its kappa band at all 12
runs; imposing a synthetic Gaussian walk on an exact fp64 run reproduces the 16-bit apparent damping at 12 / 12.  The
phase error is the walk and nothing else does it.  std misses (a) because its remaining theta (0.09–0.23) is the
across-amplitude noise, below the predicted V_perp^{1/2} of 0.2–0.33 at the same cells, and not a phase drift (the
estimator is in band); the registered 0.05 bound ignored std's large kappa.  The std failure of (c) and the low std
ratios of (b) (0.63–0.82 ≈ 1 / sqrt 1.7) are the same factor as T1: the walk of std is faster than its single-step d.
The linear equilibrium does not stop the walk, but its walk no longer moves the wave (theta / kX 0.02–0.2): the
nonlinear advection term u·∇u is what turns a mean-flow walk into a phase.

## L5: what feeds d_y (24 BF16 points, single steps)

| collision | d_y(STO) / 6.5 N A^2 | d_y(all) / d_y(STO) | groups that carry d_y | d_y with compensated store / d_y(all) |
|---|---|---|---|---|
| proj | 0.93 (0.53–1.39) | 1.08 (0.78–1.72) | STO 0.93 of d_y, equilibrium groups < 1e-27 | 0.032 (0.0006–0.45) |
| irb | 0.95 (0.55–1.39) | 1.03 (0.78–1.53) | STO 0.97 | 0.017 (0.0007–0.27) |
| std | 0.94 (0.56–1.42) | 15 (9.6–24.8) | PR (the diagonal feq polynomial) 1.04, STO 0.07 | 0.95 |
| std/l4 | 1.01 (0.60–7.3) | 1.17 (0.12–8.6) | STO 0.86, REL up to 0.97 at single points | 0.21 |

Registered (a) STO >= 70 % at proj/irb: 24 / 24 each; (b) std: SUM + DIV + PR >= 70 % and d_y(all)/d_y(STO) in
10–20: 24 / 24 by the per-point criteria (median 15); (c) STO within 2x of 6.5 N A^2: 24 / 24 for std, proj, irb,
22 / 24 for std/l4; (d) compensated store cuts d_y >= 10x at proj 19 / 24, irb 22 / 24, std unchanged 24 / 24.  F6
(any collision with d_y < 0.5 d_y(STO), summed over the snapshots of a point) does not fire: 0 / 24 for every
collision (single std/l4 snapshots go down to 0.12, the table's ranges are per snapshot).  The store part is a floor for every collision tested, but it is not a floor for every
scheme: the compensated store removes it in single steps.  Over a run, though (T4d), theta falls only 2.4–6x, not the
>= 3.2x that a 10x smaller d gives: Var J_y / sum d is 1.3–2.3 for the compensated runs, so the residual (REL, the
relaxation rounding, 0.025 of d_y) walks faster over a run than in single steps, as std's polynomial part does.

## Deviations, records, cost

- The first T4/T5 summaries took the replica variance along time (`TH.var(0)`); fixed to axis 1 in the run code before
  the T3 and T1 runs, and the analysis uses the per-replica records (`th_sub`, `kx_sub`) for every run (e7ffd9a).
- The compensated store (L5d, T4d) was added to the registration before any run but after the L5 single steps.
- Seed salts "V14" and "v14impose" kept after the rename from v14 to v13 (they fix the frozen predictions).
- The walk / rest split of Var theta and the std factor 1.7 are post hoc.
- Core-hours (tsp user time on host B): smoke 0.01, T3 candidates 0.09, predictions 0.23, runs 18.95; total 19.3 of the
  36 estimated (x3) and the 90 cap.  The runs went to nice 19 at about 15:00 on 2026-11-15 when host B was oversubscribed.

## What H3 can claim

Practical magnitudes are lattice spacings of displacement per decay time, theta N / 2 pi.

1. **Supported.**  In fully rounded SR LBM the conserved mean cross-flow random-walks, and the wave is advected by it:
   the Fourier phase equals k times the time integral of the recorded mean flow (corr 0.997, up to 12 rad).
2. **Supported.**  The phase error grows as a diffusion with exponent ~t^3 in variance (log-slope 2.5–3.2 against
   2.8–3.1 predicted with the decaying amplitude; 59 / 60 points); F2 never fires.
3. **Supported.**  The law with single-step d and no fitted parameter predicts theta_rms(T) out of sample within 1.5x at
   37 / 38 points (0.024–3.5 rad, BF16 and FP16, omega 1.8–1.98).  For proj and irb it is accurate to ~10 %; for std
   it is low by sqrt 1.7 (the over-run walk of std is 1.7x its single-step rate; why is not established).
4. **Supported.**  At finite amplitude and low viscosity the dominant failure of the sin estimator is this phase, not
   an amplitude error: removing the walk returns the estimator to its kappa band at 12 / 12 runs, imposing a synthetic
   walk on an exact run reproduces the 16-bit apparent damping at 12 / 12, and the modulus estimator stays in band at
   18 / 22 runs with theta >= 0.3.
5. **Supported.**  The magnitude is large: BF16 U 0.08 at omega 1.98, N 41, the wave is displaced 32 lattice spacings
   rms per decay time with std (theta 4.9) and 7 with proj (1.05); at omega 1.9, N 94: 24 (std) and 4 (proj); FP16 U
   0.08 omega 1.98 N 96: 33 (std) and 7 (proj).  theta = 0.3 is reached at N ≈ 96 / 47 / 18 (BF16, omega 1.9 / 1.95 /
   1.98, proj) and 39 / 19 / 7 (std).
6. **Supported.**  Part of the rate is set by the store rounding, which no collision tested removes: d_y(STO) = (0.93–
   1.01) x 6.5 N A^2 for std, proj, irb and std/l4, and proj and irb sit on it (d_y / d_y(STO) ≈ 1.05).  The rest of
   std's 15x is the rounding of the diagonal equilibrium polynomial, which the projected collisions remove.
7. **Not supported as "no scheme".**  A compensated store (put the y-momentum of seven rounding errors into the last two
   populations) cuts the single-step d_y of proj/irb 30–60x and theta 2.4–6x over a run; the floor is a property of
   the plain store, not of 16-bit rounding as such.  H3 holds for "no choice of collision", not "no choice of store".
8. **Not supported.**  "Not an amplitude error" as a universal statement: for std at small theta the across-amplitude
   noise (theta − kX) is as large as the walk part (T1 U 0.01; T4a std remove leaves 0.09–0.23 rad).
9. **Supported (mechanism).**  The advection needs the nonlinear equilibrium: with a linear equilibrium J_y still walks
   but the wave does not move (theta / kX 0.02–0.2).
10. **Untested.**  N_x > 1 (a 2D flow whose structures are advected by a walk that is not uniform), other wave numbers,
    fp32, the compensated store with std and with an equilibrium that conserves its own rounding, the cause of std's
    over-run d factor and of the residual walk under the compensated store, and RtN beyond one point (it walks
    deterministically per replica: theta 0.14 proj, 7.2 std at BF16 omega 1.95 N 38).  RZ does not walk (kX 0.006).
