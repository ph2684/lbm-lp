# v13 reserve: collisions of existing codes at low viscosity, fully 16-bit (results)

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


Against the registration `notes/v13-mrt-prereg.md` (committed 5ee540a before any run).  Reserve material: the paper is
not changed.  Code `scripts/v13_mrt.py`, `scripts/v13_analysis.py`, kernel `scripts/v11_controls.py` (`_colx` coll 3 =
`imx`, 4 = `irb`), tests `tests/test_colx_mrt_exact.py`.  Records `results/v13_momentum.json`, `v13_pred.json`,
`v13_runs.jsonl.gz`, `v13_ghost.jsonl.gz`; tables `results/v13_M1.md` … `v13_M4.md` (every point), `v13.json`.

Names: `std` population BGK/TRT, `proj` projected (v12), `imx` increment MRT with a dense stored M^-1, `irb` increment
MRT relax-then-divide-by-norm-then-M^T; rates `/bgk` (all omega) and `/l4` (omega_- = 2 - omega_+, Lambda = 1/4; so
`std/l4` is the population TRT at Lambda = 1/4).  Units: momentum/mass change eps, kappa eps^2/N, c = beta_1 chi.

## Answers

**(i) Is increment MRT in proj's class at low viscosity, for every operation order?  Yes.**  Both orders (`imx`,
`irb`), both rate sets, fp16 and bf16, omega_+ = 1.5–1.98: total momentum change per step 0.355–0.389 eps (proj
0.332–0.379; std/bgk 2.8–4.2), mass change 0.349–0.390 (proj 0.339–0.385; std/bgk 1.16–1.56); sampled kappa 0.13–0.20
= 0.88–1.16 x proj (std/bgk 6.9–11.7); over a decay time sd(beta) within [0.8, 1.25] of the sampled-kappa prediction at
39–49 of 42–50 points, kappa_eff flat in omega (pooled slopes −0.19 to +0.16; std/bgk +1.96); RZ c = 0.96–1.04 x proj
(c ≈ 0.70 fp32, 0.71–0.78 16-bit; std/bgk 9.7–13.9).  The two orders cannot be told apart (all differences within
sampling error).  Registered P1, P2, P3, P5a pass for both; P5b fails for the l4 rates only, through the omega = 0.6
lever point (see M4), not at low viscosity.

**(ii) Does TRT at Lambda = 1/4 keep its single-step advantage over a decay time?  Over standard BGK, yes; below the
projected floor, no.**  At omega_+ >= 1.9 std/l4 has kappa_eff = 0.06–0.17 over a decay time, 0.005–0.025 x std/bgk
(6.9–17) at every point, no lost replica, no non-finite value.  But the single steps at small chi promised less than
proj (sampled kappa 0.03–0.07 on the N = 32/64 lines at 1.95–1.98); over the run sd exceeds that prediction by
1.25–1.74 and kappa_eff ends at 0.5–1.4 x proj/l4.  So the registered P4 verdict is **inconclusive** (band 68 % of 19
points, between 60 and 80 %), while the ratio criterion (<= 0.1) holds with a factor 4 to spare.  Its mass change per
step stays at the std/bgk level (1.47–1.55 eps) and RZ c at 0.59–1.52 (0.04–0.11 x std/bgk).  Its non-equilibrium odd content (q + j, measured after the registered q_x measure proved to be the amplitude error) is 0.14–0.32 eps at 1 decay time, 0.18–0.30 x std/bgk, and decays with the wave.

**(iii) Is any collision as bad as or worse than standard BGK at omega → 2?  No.**  At omega_+ >= 1.9 the largest
ratios to std/bgk (registered threshold 0.5) are: std/l4 kappa 0.021, kappa_eff 0.025, c 0.113; proj, imx, irb kappa
<= 0.020, kappa_eff <= 0.03, c <= 0.061.  Two qualifications: std/l4 changes the mass as much as std/bgk (above), and
at omega_+ = 0.6 (omega_- = 1.4, not low viscosity) std/l4 is worse than std/bgk (kappa 5.6–5.9 vs 1.1, c 9–10 vs
4.5–5.3).

## M1: total momentum and mass per SR step (P1)

N 32, 1024 replicas, rms of the change of sum J_x / sum M (eps); sampling error of an rms ≈ 2.2 %.  Full table
`results/v13_M1.md`.

| format | omega_+ | std/bgk | proj/bgk | imx/bgk | irb/bgk | std/l4 | proj/l4 | imx/l4 | irb/l4 |
|---|---|---|---|---|---|---|---|---|---|
| fp16 dJ | 1.5 | 3.10 | 0.349 | 0.368 | 0.378 | 1.08 | 0.364 | 0.363 | 0.356 |
| fp16 dJ | 1.9 | 4.14 | 0.367 | 0.360 | 0.367 | 0.327 | 0.359 | 0.376 | 0.355 |
| fp16 dJ | 1.98 | 4.15 | 0.366 | 0.389 | 0.366 | 0.131 | 0.344 | 0.366 | 0.363 |
| bf16 dJ | 1.98 | 3.68 | 0.375 | 0.358 | 0.369 | 0.139 | 0.348 | 0.367 | 0.358 |
| fp16 dM | 1.98 | 1.56 | 0.377 | 0.371 | 0.373 | 1.51 | 0.339 | 0.381 | 0.379 |
| bf16 dM | 1.98 | 1.52 | 0.373 | 0.382 | 0.383 | 1.52 | 0.348 | 0.356 | 0.370 |

P1: 135/140 checks pass.  All increment-MRT and proj/l4 checks pass.  The 5 failures are std/l4 dJ against the model
sqrt(p^2 + C omega_-^2) at omega_+ >= 1.9 (ratios 0.36–0.77): std/l4 goes **below** the proj floor (0.13 at 1.98).
Post hoc diagnostic (not registered; fp16, 1.98, rms dJ with only one operation group rounded): std/l4 0.131 all /
0.041 equilibrium / 0.001 relaxation / 0.364 store only; proj/bgk 0.366 / 0 / 0.004 / 0.366.  So the store rounding
alone gives the proj floor; with all operations in 16-bit, population TRT at omega_- → 0 often lands on the grid and
the store is then exact.  The registered P1 verdict for std/l4 stays a fail; the effect is a correlation of the
rounding errors, not a conservation property (the mass change of std/l4 is that of std/bgk).

## M2: sampled kappa (P2)

512 single SR steps at 0.2/0.6/1 decay times; chi = 0.3 lines (full: `results/v13_M2.md`).

| format | omega_+ | N | std/bgk | proj/bgk | imx/bgk | irb/bgk | std/l4 | proj/l4 | imx/l4 | irb/l4 |
|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 0.6 | 324 | 1.12 | 0.132 | 0.141 | 0.138 | 5.58 | 0.138 | 0.121 | 0.131 |
| fp16 | 1.5 | 122 | 6.9 | 0.146 | 0.144 | 0.149 | 0.85 | 0.144 | 0.146 | 0.138 |
| fp16 | 1.9 | 49 | 10.2 | 0.141 | 0.149 | 0.140 | 0.157 | 0.135 | 0.129 | 0.143 |
| fp16 | 1.98 | 21 | 11.3 | 0.147 | 0.151 | 0.141 | 0.140 | 0.139 | 0.154 | 0.134 |
| bf16 | 1.9 | 17 | 9.77 | 0.141 | 0.140 | 0.138 | 0.165 | 0.154 | 0.143 | 0.153 |
| bf16 | 1.98 | 8 | 10.1 | 0.145 | 0.136 | 0.143 | 0.151 | 0.189 | 0.193 | 0.198 |

| test | points | met | ratio range | verdict |
|---|---|---|---|---|
| P2a imx (bgk, l4) / proj | 35, 35 | 100 % | 0.88–1.15 | pass |
| P2a irb (bgk, l4) / proj | 35, 35 | 100 % | 0.88–1.16 | pass |
| P2b imx, irb / std/bgk at omega >= 1.9 | 19 each | 100 % | 0.011–0.020 | pass |
| P2c std/l4 vs kappa_proj/l4 + D (omega_-/omega)^2 | 42 | 81 % | 0.23–1.22 | pass |

The P2c misses are the small-chi points at 1.95–1.98, where std/l4 is below the proj floor (0.03–0.07), as in M1.

## M3: SR runs over a decay time (P3, P4)

64 replicas at the K1 points (chi 0.3 and 3, N 32 and 64); per-point table `results/v13_M3.md`.

| collision | points | sd ratio in [0.8, 1.25] | geo-mean ratio | lost replicas | P3 | slope d ln kappa_eff / d ln omega (95 %) |
|---|---|---|---|---|---|---|
| std/bgk | 50 | 47 | 1.01 | 0 | pass | +1.96 (1.84, 2.09) |
| proj/bgk | 50 | 47 | 0.95 | 0 | pass | −0.09 (−0.21, 0.03) |
| imx/bgk | 50 | 47 | 0.95 | 0 | pass | −0.19 (−0.31, −0.06) |
| irb/bgk | 50 | 49 | 0.95 | 0 | pass | −0.03 (−0.15, 0.09) |
| std/l4 | 42 | 36 | 1.02 | 0 | pass | −3.08 (−3.22, −2.96) |
| proj/l4 | 42 | 41 | 0.95 | 0 | pass | −0.08 (−0.22, 0.04) |
| imx/l4 | 42 | 39 | 0.92 | 0 | pass | +0.05 (−0.09, 0.17) |
| irb/l4 | 42 | 42 | 0.95 | 0 | pass | +0.16 (0.00, 0.30) |

P3 passes for every collision; the pooled slopes of imx and irb are inside [−0.7, 0.7] (registered).  kappa_eff at
omega_+ >= 1.9: std/bgk 6.9–17; proj 0.09–0.22; imx, irb (both rates) 0.08–0.22; std/l4 0.06–0.17.

P4 (omega_+ >= 1.9, 19 points per collision):

| collision/l4 | band fraction | kappa_eff / std/bgk | sd ratio range at the misses | lost | registered verdict |
|---|---|---|---|---|---|
| std | 0.68 | 0.005–0.025 | 1.25–1.74 (N 32/64, chi 0.01–0.08), 0.79 (fp16 N 11) | 0 | inconclusive |
| proj | 1.00 | 0.007–0.020 | – | 0 | advantage holds |
| imx | 0.95 | 0.007–0.028 | 0.78 (fp16 N 11) | 0 | advantage holds |
| irb | 1.00 | 0.006–0.020 | – | 0 | advantage holds |

Non-hydrodynamic content.  **Deviation from the registration.**  The registered measure, the rms of the q_x moment of
(SR − fp64 companion), turned out to be the hydrodynamic amplitude error: q_eq = −j in the Lallemand–Luo basis, and the
recorded q_x rms is within 0.1–12 % of the j_x rms at 1 decay time for every l4 run at omega_+ >= 1.9 (e.g. fp16 N 64 1.98 std/l4: q_x 6.10,
j_x 6.09).  Its "growth > 2x" flag (std/l4 2.48, proj/l4 2.07 at fp16 N 64 1.98; proj/bgk 2.03 at the same point) is
the random-walk growth of the amplitude error over many steps, not a ghost, and the q_x ratio l4/bgk of std
(0.10–0.23) only reflects the large amplitude error of std/bgk.  The non-equilibrium odd content q + j of (SR −
companion) was therefore measured in an extra run (`v13_mrt.py ghost`, same seeds, the omega_+ >= 1.9 points without
the N = 64 lines; its j_x reproduces the main run bit for bit):

rms of (q_x + j_x) of (SR − companion) at 1 decay time, eps, 14 points per collision (per point:
`results/v13_M3_ghost.md`):

| collision | (q+j)_x at 1 decay time | growth 0.25 → 1 decay time | l4 / bgk (registered [0.5, 2]) | non-finite | "goes wrong" flag |
|---|---|---|---|---|---|
| std/bgk | 0.50–1.44 | 0.42–0.58 | – | 0 | – |
| proj/bgk | 0.27–0.65 | 0.42–0.52 | – | 0 | – |
| imx/bgk | 0.61–1.61 | 0.44–0.49 | – | 0 | – |
| irb/bgk | 0.64–1.49 | 0.41–0.50 | – | 0 | – |
| std/l4 | 0.14–0.32 | 0.45–0.52 | 0.18–0.30 (0/14 in band) | 0 | no |
| proj/l4 | 0.14–0.33 | 0.44–0.51 | 0.46–0.55 (7/14) | 0 | no |
| imx/l4 | 0.12–0.29 | 0.46–0.52 | 0.14–0.20 (0/14) | 0 | no |
| irb/l4 | 0.12–0.28 | 0.45–0.52 | 0.15–0.21 (0/14) | 0 | no |

Nothing goes wrong with Lambda = 1/4 over a decay time: no lost replica, no non-finite value, and the ghost content
does not grow; it decays with the wave (factor 0.41–0.58 from 0.25 to 1 decay time; the amplitude falls by e^-0.75 =
0.47), so it is slaved to the amplitude, not a free AR(1) mode.  The registered band [0.5, 2] for l4/bgk is missed on
the favourable side: Lambda = 1/4 carries 3–7 times less odd ghost content than the BGK rates (2 times for proj).  The
AR(1) symmetry argument of the registration does not describe these runs.

## M4: RZ (P5)

c = mean(beta_1) chi; fp32 chi = 300 (4 replicas), 16-bit N = 12 (8 replicas); sampled c in `results/v13_M4.md`.

| format | omega_+ | std/bgk | proj/bgk | imx/bgk | irb/bgk | std/l4 | proj/l4 | imx/l4 | irb/l4 |
|---|---|---|---|---|---|---|---|---|---|
| fp32 | 0.6 | 4.52 | 0.705 | 0.708 | 0.708 | 9.93 | 0.708 | 0.710 | 0.710 |
| fp32 | 1.9 | 13.4 | 0.703 | 0.703 | 0.703 | 1.52 | 0.703 | 0.703 | 0.703 |
| fp32 | 1.98 | 13.9 | 0.696 | 0.698 | 0.698 | 0.775 | 0.698 | 0.698 | 0.698 |
| fp16 | 0.6 | 5.24 | 0.500 | 0.568 | 0.570 | 9.19 | 0.489 | 0.367 | 0.351 |
| fp16 | 1.98 | 13.4 | 0.693 | 0.711 | 0.710 | 0.588 | 0.734 | 0.712 | 0.706 |
| bf16 | 0.6 | 5.32 | 0.564 | 0.620 | 0.646 | 8.95 | 0.542 | 0.443 | 0.458 |
| bf16 | 1.98 | 12.5 | 0.733 | 0.725 | 0.725 | 1.17 | 0.726 | 0.738 | 0.741 |

| test | checks | met | ratio range |
|---|---|---|---|
| P5a imx, irb / proj (bgk) | 21 each | 21 | 0.98–1.14 |
| P5a imx, irb / proj (l4) | 18 each | 18 | 0.72–1.02 (0.96–1.02 at omega >= 1.5) |
| P5b c(1.98)/c(0.6), bgk | 3 each | 3 | 0.99–1.25 |
| P5b c(1.98)/c(0.6), l4 | 3 each | 1 | 0.98–2.01 (fails fp16, bf16) |
| P5c std/l4 model | 18 | 16 | 0.68–1.39 (fails at 1.98 in fp16 and bf16) |

The P5b failures come from the omega = 0.6 point with l4 rates (omega_- = 1.4), where imx/irb lie **below** proj (fp16
0.35–0.37 vs 0.49), not from low viscosity; at omega >= 1.5 the l4 values are flat (0.70–0.78).  std/l4 at 1.98 is off
its model both ways (fp16 0.59 below, bf16 1.17 above), in line with the sub-floor store rounding of M1.  No replica
lost in any RZ run.

## M5: the corner where the SR law fails (registered after M1–M4, before the M5 runs)

The WP2 points with omega >= 1.7, chi <= 0.1: BF16 r = U/eps_u = 20.48 (the failing cell, 12 points), BF16 r = 2.56
(12) and FP16 r = 20.48 on the chi = 0.1 line (4; the rest of the FP16 contrast was cut before any run, as `_colx`
costs 2x `sr_law._col`).  Same states, seeds and replicas as WP2 (64), collisions std/bgk, proj/bgk, irb/bgk, std/l4.
Estimators: sin = the WP2 sin projection; mod = modulus of the Fourier coefficient at k (invariant under a shift of the
wave).  D_x, D_y = per-step growth of the variance over replicas of the k = 0 momentum of (SR − companion), eps^2.
Per run: `results/v13_M5.md`; records `results/v13_m5.jsonl.gz`, `v13_m5_pred.jsonl.gz`.

Failing cell, per point: sd(beta) / sampled-kappa prediction, sin / mod (lost replicas of 64, sin; mod loses none):

| chi | N | omega | std/bgk | proj/bgk | irb/bgk | std/l4 |
|---|---|---|---|---|---|---|
| 0.01 | 172 | 1.7 | 2.97 / 1.11 (1); D_y 107 | 1.29 / 1.11 (0); D_y 3.83 | 1.18 / 1.04 (0); D_y 3.9 | 0.974 / 0.877 (0); D_y 6.31 |
| 0.01 | 94 | 1.9 | 2.76 / 1.18 (18); D_y 60 | 2.32 / 1.03 (0); D_y 1.8 | 3.9 / 1.04 (0); D_y 2.46 | 3.05 / 1.36 (0); D_y 2.12 |
| 0.01 | 66 | 1.95 | 3.47 / 1.12 (37); D_y 45 | 6.58 / 1.03 (0); D_y 1.49 | 3.87 / 0.732 (0); D_y 0.962 | 9.24 / 1.04 (0); D_y 1.6 |
| 0.01 | 41 | 1.98 | 0.95 / 1.11 (48); D_y 21.3 | 10.2 / 0.974 (10); D_y 1.02 | 14.1 / 0.931 (9); D_y 1.04 | 22.8 / 1.26 (31); D_y 5.22 |
| 0.03 | 100 | 1.7 | 0.962 / 0.956 (0); D_y 38.2 | 0.786 / 0.772 (0); D_y 1.9 | 1 / 0.961 (0); D_y 2.23 | 0.946 / 0.933 (0); D_y 3.21 |
| 0.03 | 54 | 1.9 | 1.72 / 0.858 (0); D_y 18.4 | 1.4 / 1.19 (0); D_y 1.1 | 1.01 / 0.94 (0); D_y 1.02 | 1.23 / 0.989 (0); D_y 1.5 |
| 0.03 | 38 | 1.95 | 2.87 / 0.963 (15); D_y 29.4 | 1.63 / 0.938 (0); D_y 0.846 | 1.61 / 0.951 (0); D_y 0.773 | 4.11 / 1.37 (0); D_y 1.23 |
| 0.03 | 24 | 1.98 | 2.84 / 1.1 (23); D_y 11.8 | 5.25 / 1.17 (0); D_y 0.595 | 4.31 / 0.863 (0); D_y 0.51 | 29.3 / 2.14 (14); D_y 4.57 |
| 0.1 | 55 | 1.7 | 0.956 / 0.949 (0); D_y 18.7 | 0.98 / 0.99 (0); D_y 0.996 | 0.968 / 0.969 (0); D_y 1.1 | 0.979 / 0.981 (0); D_y 1.27 |
| 0.1 | 30 | 1.9 | 1.07 / 1.01 (0); D_y 15.9 | 0.982 / 0.949 (0); D_y 0.675 | 0.851 / 0.827 (0); D_y 0.543 | 1.33 / 1.31 (0); D_y 0.952 |
| 0.1 | 21 | 1.95 | 1.27 / 1.18 (0); D_y 9.71 | 1.33 / 1.13 (0); D_y 0.509 | 1.13 / 1.06 (0); D_y 0.409 | 2.09 / 1.17 (0); D_y 1.64 |
| 0.1 | 13 | 1.98 | 2.58 / 1.02 (6); D_y 6.78 | 2.45 / 1.02 (0); D_y 0.438 | 1.65 / 1.22 (0); D_y 0.286 | 26.5 / 1.36 (5); D_y 7.75 |

| failing cell (12 points, 768 replicas) | std/bgk | proj/bgk | irb/bgk | std/l4 |
|---|---|---|---|---|
| in band [0.8, 1.25], sin / mod | 3 / 12 | 2 / 11 | 6 / 11 | 4 / 6 |
| \|z\| <= 3 for mean beta, sin / mod | 4 / 12 | 5 / 12 | 5 / 12 | 3 / 10 |
| lost replicas, sin / mod | 148 / 0 | 10 / 0 | 9 / 0 | 50 / 0 |
| mean beta range, sin | 0.005–0.78 | 0.001–0.43 | −0.001–0.52 | −0.001–0.71 |
| mean beta range, mod | −0.05–0.07 | −0.012–0.006 | −0.007–0.003 | −0.007–0.041 |
| D_y (eps^2 per step) | 6.8–107 | 0.44–3.8 | 0.29–3.9 | 0.95–7.7 |
| D_x | 178–1960 | 2.1–30 | 2.4–26 | 4.4–98 |

Verdicts against the registration:
* Q1 **pass**: std reproduces the WP2 beta arrays at 28 / 28 points (and the lost replicas).
* Q2 **partial**: D_x / D(std) = 0.007–0.018 for proj and irb, inside x3 of (M1 dJ ratio)^2 = 0.010–0.013 at 12 / 12
  points; D_y / D(std) = 0.021–0.065, 2–5x above it (4 / 12, 2 / 12); std/l4 8 / 12 (x), 3 / 12 (y, up to 1.14: its y
  walk is not reduced at omega 1.98).  The std variance grows but not linearly: var(t_end)/var(t_end/2) = 1.07–1.82
  (8 / 24 in [1.6, 2.5]; 16 / 24 in the F3 window [1.3, 3]).  Post hoc: D_y scales as U^2 (geo-mean ratio r 20.48 /
  2.56: 75, 61, 68, 149 for the four collisions; 64 expected), so the step variance falls as the wave decays — a
  random walk with a decaying rate (pure A^2 decay gives 1.37).
* Q3 **fail**: proj and irb with the sin estimator are in band at 2 / 12 and 6 / 12, lose 10 and 9 replicas, mean beta
  up to 0.43 and 0.52 (at omega 1.95–1.98, chi 0.01–0.03), with D_y 16–47x below std.
* Q4 **pass**: std with the modulus estimator is in band at 12 / 12 (sin 3 / 12), |z| <= 3 at 12 / 12, no lost replica.
* Q5 **pass except std/l4**: BF16 r 2.56 in band at 11–12 / 12 for std, proj, irb (both estimators), FP16 r 20.48 at 4 / 4
  for all; std/l4 at r 2.56 7 / 12 with both estimators (its sd exceeds the single-step prediction at small chi, as in
  M3).
* Falsifiers: **F1 fires as registered** (proj, irb out of band at >= 40 % of the cell and lose replicas while D_y is
  16–47x below std); F2 does not (modulus 12 / 12); F3: 8 / 24 std ratios outside [1.3, 3] (decaying rate, above).

Post hoc reading (not registered).  The rms phase shift that the measured walk implies, theta = k rms(integral of
the column-mean u_y of (SR − companion)) (u_y = eps J_y / (36 N)), orders the sin–mod excess of mean beta for all four
collisions and all 112 runs on one curve: theta < 0.1: excess 0.001, no lost replica (67 runs); 0.2–0.3: 0.04;
0.3–0.5: 0.10; 0.5–1: 0.24–0.38 with replicas lost; > 1: 0.5–0.8, 210 lost replicas.  theta grows as sqrt(D) T^{3/2} /
N^2, so a walk 16–47x slower only reduces theta 4–7x; in the cell theta reaches 5.1 (std), 1.0–1.1 (proj, irb) and 2.5
(std/l4).  So the mechanism of sr-law §4 / §7.4 is confirmed — the wave is advected by the SR walk of the k = 0
cross-flow, not damped, and a shift-invariant estimator restores the variance law for every collision — while the
registered expectation that a momentum-conserving collision removes the failure is falsified: the y walk is not set
by the collision's write-back alone (proj/irb walk in y at 2–6 % of std, in x at 1 %).  std/l4 keeps a small real
excess at omega 1.98 (mod: mean beta 0.04, z 6–8, sd ratio 1.4–2.1).

## Records, cost, deviations

* Paired with v11/v12: the std and proj BGK SR points that coincide with v11 K1 reproduce its beta arrays bit for bit;
  all 26 RZ points that coincide with v12 (after its TwoSum fix of the RZ kernels) do as well (the 13 RZ points that
  differ from v11 K1 are those that the v12 fix changed).
* CPU core-hours on the shared host (tsp user time): tests 0.004, M1 + M2 + M3/M4 13.4, ghost run 1.10; total
  14.5 (cap 15).  M5: 6.5 (own cap 15; estimate 8.0 at x3).  The registered estimate (4.0 for M3/M4) was 3.2x too low (12.9 measured).
* Deviations: (1) the bf16 shift of nu from a folded M^-1 S at omega 1.98 is ≈ 20 %, not "20–40 %" (registration
  wording); folding is still not run.  (2) the q_x measure of P4 replaced by q + j as above.  (3) the std/l4 store
  diagnostic of M1 is post hoc.  (4) the ghost run covers 14 of the 19 P4 points (the N = 64 lines were left out to
  stay under the cap); its registered l4/bgk band is missed on the favourable side.  (5) M5: the FP16 contrast was cut to the chi = 0.1 line before
  any run (cost of `_colx`); the phase-shift reading and the U^2 scaling are post hoc.

## What this would let the paper say

1. "The momentum write-back is not specific to the projected collision: increment-form MRT with zero rates for density
   and momentum, in either natural operation order, conserves total momentum and mass to the same round-off floor and
   has the same kick variance, viscosity-independent, down to omega = 1.98 in fp16 and bf16." — **supported** (M1–M4).
2. "Standard population BGK is the outlier: at omega >= 1.9 its kick variance and RZ coefficient are 50–200 times those
   of collisions that conserve momentum in the arithmetic." — **supported** (M2–M4, ratios 0.005–0.06).
3. "TRT at Lambda = 1/4 removes most of the low-viscosity penalty of population BGK over a decay time." — **supported**
   (kappa_eff 0.005–0.025 x std/bgk, no lost replicas), with the caveat that it does not conserve mass better than BGK.
4. "TRT at Lambda = 1/4 is more accurate than the projected collision at omega → 2." — **not supported**: below proj in a
   single step at small chi, but at the projected level over a decay time (registered P4 inconclusive).
5. "Any moment-space collision is safe in 16-bit at low viscosity." — **not supported**: only the increment form with
   exact conserved rows was tested; a folded M^-1 S changes nu by up to 20 % in bf16, and the full back-transform
   (`mrt`) is a v11 record only.
6. "Where the variance law fails (large amplitude, BF16, omega >= 1.7, chi <= 0.1), the wave is not damped but
   advected by an SR random walk of the conserved cross-flow whose rate scales as U^2; an estimator invariant under
   the shift restores the law for every collision tested." — **supported** (M5: Q4 12 / 12, modulus in band at 11–12 /
   12 for std, proj, irb; one phase-shift curve for all 112 runs; post hoc in part).
7. "A collision that conserves momentum in the arithmetic removes this failure." — **not supported** (M5 Q3 / F1: proj
   and irb still out of band at 6–10 of 12 points with lost replicas).
