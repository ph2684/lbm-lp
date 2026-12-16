# v13 reserve: collisions of existing codes at low viscosity (registration)

Committed before any run.  Reserve material; v12 is not changed.  Code `scripts/v13_mrt.py` (designs, runs),
`scripts/v11_controls.py` `_colx` (kernel), tests `tests/test_colx_mrt_exact.py`.  Results go to `notes/v13-mrt.md`.

## Collisions

All in the sigma form of the kernel (sigma = 2 - omega, rate applied as fl(sigma n) - 2n = -omega n, as `proj`), so
the rates are the stored rates of the standard collision and every collision has the same viscosity.

* `std` population-space BGK / TRT (the v12 standard), `proj` the projected collision (v12) — references.
* `imx` increment-form MRT, Lallemand–Luo moments, zero rates for rho, j: n_k = fl(m_k - m_eq,k) for the six
  non-conserved moments (m_eq as in the existing moment collision), r_k = -omega_k n_k, G* = fl(G + Delta),
  Delta_i = sum_k fl(MI_ik r_k) with MI = M^-1 = M^T N^-1 **stored as a dense matrix** in the format (textbook order).
* `irb` the same with the orthogonality written out: b_k = fl(r_k / N_k), Delta_i = sum_k M_ki b_k (exact products).
  The two are the natural orders of a code: a dense precomputed inverse vs. relax-then-back-transform.  Both run.
* Not run: M^-1 S folded into one stored matrix.  In a 16-bit format folding rounds omega itself, which changes nu by
  about eps omega / (1 - omega/2) (fp16 ≈ 2.5 %, bf16 ≈ 20–40 % at omega 1.98): a constant error, not round-off; a
  sigma-form code does not fold.  The full back-transform (`mrt`) is not re-run (v11 K1 records).
* Rates: `bgk` (all non-conserved rates omega) and `l4` (even omega_+ = omega, odd q_x, q_y: omega_- = 2 - omega,
  Lambda = 1/4; the population TRT `std`/`l4` is item 2b of the task).  l4 is skipped at omega = 1 (it is BGK).

Kernel checks (done before this commit): imx (exact M^-1) and irb equal std in fp64 to < 1e-14 over 2000 steps, BGK
and TRT; both correctly rounded against exact rationals (fp16/bf16/fp32, RNE/RZ, 36 cases); the stored MI keeps
zero density and momentum exactly (M_ki are powers of two).

## Design (paired with v12/K1: same column shear wave, U = 0.01, seeds; std/proj BGK reproduce K1 records)

omega_+ in {1.5, 1.7, 1.9, 1.95, 1.98} plus 0.6, 1.0 as lever arm; fp16, bf16; 4 collisions x 2 rate sets.
* M1 one SR step, N 32, 1024 replicas (design of `v12_checks.py momentum`): rms change of total J_x and mass / eps.
* M2 sampled kappa (512 single SR steps at 0.2/0.6/1 decay times, units eps^2/N) and sampled RZ c at every run point.
* M3 SR runs, 64 replicas, K1 points: chi 0.3 and 3 (N >= 8), N = 32 and 64 (0.01 <= chi <= 30).  Moments of
  (SR - fp64 companion) recorded at 0.25, 0.5, 1 decay time (non-hydrodynamic content), lost replicas, mean beta.
* M4 RZ: c = mean(beta_1) chi; fp32 chi = 300 (4 replicas), fp16/bf16 N = 12 (8 replicas).
Estimate 4.0 core-hours (cap 15; over the cap, the N = 32/64 lines at 0.6 and 1.0 go first).

## Predictions (from the identity j* = j + omega_-[j(G_eq) - j]) and criteria

P1 (M1) imx, irb, both rates, and proj/l4: rms dJ and dM in [0.67, 1.5] x proj/bgk at every omega and format (proj
0.35–0.38).  std/l4: rms dJ = sqrt(p^2 + C omega_-^2) within ±25 %, p and C fitted on std/bgk and proj/bgk of M1.
P2 (M2) imx, irb: kappa in [0.67, 1.5] x proj (same rates) at >= 90 % of points with omega >= 1.5, and <= 0.1 x
std/bgk at omega >= 1.9 (expected 0.09–0.22).  std/l4: kappa = kappa_proj/l4 + D (omega_-/omega)^2, D = kappa_std/bgk
- kappa_proj/bgk at the same point, within [0.67, 1.5] at >= 80 %.
P3 (M3) sd(beta) / predicted sd in [0.8, 1.25] at >= 80 % of points per collision and rate set (a point losing > 10 %
of replicas fails).  imx, irb: pooled d ln kappa_eff / d ln omega over all omega inside [-0.7, 0.7].
P4 (M3, l4 over a decay time) at omega_+ >= 1.9: band of P3 at >= 80 % and kappa_eff(std/l4) <= 0.1 kappa_eff(std/bgk)
at every point → the single-step advantage holds; band < 60 % or a ratio > 0.2 → it does not; otherwise inconclusive.
Non-hydrodynamic content: an AR(1) ghost with rate w has stationary variance ∝ 1/(w(2 - w)), the same for omega_- =
2 - omega_+ (l4) and omega_+ (bgk), so rms q_x(l4)/q_x(bgk) at 1 decay time in [0.5, 2] for each collision.  Flag
"goes wrong": any lost replica, that ratio > 10, or q rms growing > 2x from 0.25 to 1 decay time.
P5 (M4) imx, irb: c in [0.67, 1.5] x proj (same rates, format) and c(1.98)/c(0.6) in [0.67, 1.5].  std/l4 fp32: c =
0.76 + 6.5 omega_- within ±20 % (c_store and B of K6); 16-bit: c_proj/l4 + (c_std/bgk - c_proj/bgk) omega_-/omega
within ±25 %.
Answers: (i) yes iff P1, P2, P5 hold for imx and irb at omega >= 1.5; (iii) "as bad as standard BGK" = kappa, kappa_eff
or c >= 0.5 x std/bgk at any omega >= 1.9 point; predicted: none.

## M5: the corner where the SR law fails (registered before the M5 runs)

Added after M1–M4.  WP2 (`results/sr_law_wp2.json`) fails at BF16, U/eps_u = 20.48, omega >= 1.7, chi <= 0.1 (4 of 12
in band, mean beta +0.2 to +0.8, up to 48 of 64 replicas lost); `notes/sr-law.md` §4, §7.4 attribute it to the SR
random walk of the conserved k = 0 momentum (u_y advects the wave through u_x u_y of the equilibrium, the sin-projected
amplitude loses weight).  The walk is fed by the momentum defect per step, small for proj and increment MRT (M1).

* Points: the 12 WP2 points with omega >= 1.7, chi in {0.01, 0.03, 0.1} at BF16 r = U/eps_u = 20.48 (failing cell) and
  at BF16 r = 2.56 (contrast); FP16 r = 20.48 cut by the budget to the chi = 0.1 and 0.03 lines and (chi 0.01,
  omega 1.98, N 117), the one FP16 point above the band (7 points).  Same N, nu, U, seeds (sr_law.Column, salt WP2)
  and replicas (64, 32 where WP2 had 32) as WP2; `_colx` coll std equals `sr_law._col` bit for bit from the same state
  and stream (checked over 500 steps before this commit).
* Collisions: std/bgk (reproduction), proj/bgk, irb/bgk (one MRT order: M1–M4 could not tell them apart), std/l4
  (omega_- = 2 - omega_hat).
* Measures per run: (a) k = 0 momentum J_x, J_y of (SR − fp64 companion), variance over replicas at the WP2 marks
  and after 1 step; walk rate D = per-step slope (eps^2); (b) beta (sin projection, the WP2 estimator): sd against the
  sampled-kappa prediction (`cx.sample_q`, `window_pred`; for std also the WP2 sd_pred), mean with its se against the
  predicted bias; (c) lost replicas (beta undefined); (d) beta from the modulus of the complex Fourier coefficient at k
  (invariant under a shift of the wave in y), same window.
* Estimate from the WP2 seconds x collision cost (1, 1.3, 1.6, 1): 4.6 core-h, x3 = 13.7 (cap 15 for M5).

Predictions and criteria (cell = BF16 r 20.48 unless stated):
Q1 std/bgk reproduces the WP2 beta of every point (same 6-digit record, same lost replicas).
Q2 std: var J_y and var J_x grow linearly (var(t_end) / var(t_end / 2) in [1.6, 2.5]) — a random walk.  proj, irb,
   std/l4: D / D(std) = (dJ(coll) / dJ(std/bgk))^2 of M1 (same format, nearest omega) within a factor 3, both
   components (proj, irb ≈ 0.010–0.013; std/l4 0.0014–0.038).
Q3 proj, irb: sd / sd_pred in [0.8, 1.25] at >= 80 % of the cell (registered P3 band), mean beta within 3 se of the
   predicted bias at >= 80 %, no lost replica.
Q4 std with the modulus estimator: in band at >= 8 of 12 cell points (sin: 4) and fewer lost replicas.
Q5 contrasts (BF16 r 2.56, FP16 r 20.48): every collision in band at >= 80 % of points with no change of verdict
   between estimators.
The attribution is falsified if (F1) proj or irb is out of band at >= 40 % of the cell or loses replicas while its
D is >= 10x below std's; or (F2) std with the modulus estimator stays out of band at >= 8 of 12 (the wave is damped,
not advected); or (F3) the std k = 0 variance is not a random walk (Q2 ratio outside [1.3, 3]).
Correction before any M5 run: the estimate above used the WP2 seconds of `sr_law._col`; `_colx` costs 2.0x on host B at the
same points (K5b vs WP2), so the full design is 27.5 core-h at x3.  FP16 is cut to the chi = 0.1 line (4 points, all
collisions); BF16 is kept whole.  Estimate 2 x 0.27 core-h x 4.9 = 2.7, x3 = 8.0.  Q5 applies to the 4 FP16 points.
