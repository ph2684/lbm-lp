# TGV crossover scan: the TGV has no shear-like chi*(nu)

Question (v8, mock-referee control): the 16-bit TGV rows of Appendix B (0.3 <= chi <= 3) never reach the
stagnated side (beta >= -0.18) and lie far above the shear-wave collapse; does the TGV have its own threshold
chi*(nu), the same law as the shear wave up to a factor, or something else?

## Runs

`scripts/tgv_crossover.py`.  TGV on N^2 nodes, U = 1e-2, RNE, sigma form, int36, shift, 16 replicas (sub-ulp
SR of the exact initial populations), NE = 2, beta per replica over lambda_64 t in [0.2, 1] (late: [1, 2])
against one fp64 run of the same flow; `second_var_runs.work` / `analyse` unchanged, block tag G (own seeds).
chi = nu |k|^2 / eps_u with the TGV |k|^2 = 2 (2 pi / N)^2 (Eq. (3)), X = chi / sqrt(nu), sigma = 2 - omega.

Design in (X, N): X = 2^(i/2) / 4 = 0.25 ... 32, N = 8 ... 512, nu = (X N^2 eps_u / (8 pi^2))^2 kept where
1 <= omega <= 1.996, so at fixed X the configurations span the whole omega range.  Cost at fixed X is
independent of N and grows as X^-2; `Fast` on the N^2 TGV costs 1.5 us per cell-step on host A (6 x the
0.25 us of the column runs that `second_var_runs.cost` assumes).

| batch | rows | host, workers | raw (not committed) |
|---|---|---|---|
| A | bf16 X = 0.25 ... 32, fp16 X = 1.41 ... 32 (87 configs + 87 fp64 refs) | host A, 9 | `<data-root>/tgv_raw/A/` |
| K | fp16 X = 1.0 (5 configs) | host A, 12, per replica | `<data-root>/tgv_raw/K/` |
| C3 | fp16 X = 0.71 (16 reps), X = 0.5 (8 reps) (8 configs + 8 fp64 refs) | host C, 24, per replica (killed three times when other users logged in); moved to host A, 12 (tsp), resumed from the host C checkpoints | `<data-root>/tgv_raw/C3/` |
| D | seeded-fp64 diagnostic (9 configs x 4 reps) | host A, 4 | `<data-root>/tgv_raw/D/` |
| E (v9) | fp16 X = 0.177 N = 512, X = 0.25 N = 512 / 384 (16 reps each + fp64 refs) | host A, 12 (tsp), per replica; restarted once from the checkpoints to drop X = 0.354 N = 384 | `<data-root>/tgv_raw/E/` |
| F (v9) | fp16 X = 0.354 N = 256, X = 0.5 N = 320; bf16 X = 0.0625 ... 0.354, N = 112 ... 352 (18 configs) (20 configs + 20 refs) | host B, 8 (tsp), per replica; 205 core-h, 26 h | `<data-root>/tgv_raw/F/` |

Not run: fp16 X = 0.354 N = 384 (sigma 0.77, 16 replicas + reference, ~42 core-h) was planned for batch E and
dropped before it started, for host availability; there are no rows for it.

`--split` runs one process per replica from the same dithered initial state and seed; with RNE it is bit-identical
to the whole job, and a replica checkpoints every 5 min and resumes bit for bit (`--selftest`).  X = 0.5 has 8
replicas (the author's choice), hence its own seeds.  Rows are classed regular (all replicas finite, -1 <= beta <= 0
within 3 s.e., late window >= -1), over (decays too fast) or growth (rate turns negative or replicas lost).

## Result 1: the regular branch falls slowly; no shear-like crossover

Regular TGV rows never approach beta = -1.  bf16: beta = -0.27 ... -0.46 for X = 0.35 ... 1.41 at sigma >= 0.4
(omega <= 1.66), the lowest -0.46.  fp16: -0.16 ... -0.27 for X = 1.0 ... 1.41, -0.36 / -0.37 at X = 0.71 and
-0.46 at X = 0.5 (N = 192, 256, omega 1.0 ... 1.8).  At X = 1.41 the shear law predicts about -0.9 in fp16 and
-1.0 in bf16; at X = 0.5 both formats' shear rows are at -1.

Fits on the regular rows (`results/tgv_crossover.md`, A + K + C3; q bootstrap 200, X0 bootstrap 400 over
configurations).  Eq. (4) has to go to beta = -1, so on the TGV it is forced to a flat curve (p ~ 1) with a
small X0; the plateau form beta = -b_inf / (1 + (X / X0)^p) describes the TGV rows with rms 0.02, but in fp16
b_inf is set by the three C3 rows and is an extrapolation (A + K alone gave 0.33, X0 = 1.92):

| format | flow | n | q, Eq. (4) (95 % LR; boot 16-84 %) | X0 at q = 1/2 (16-84 %), p | plateau b_inf, X0, p | lowest beta |
|---|---|---|---|---|---|---|
| fp16 | TGV | 36 | 0.55 [0.50, 0.60]; 0.50-0.70 | 0.44 (0.43-0.46), 1.2 | 0.78, 0.64, 1.3 | -0.46 |
| fp16 | shear 60 | 48 | 0.45 [0.35, 0.50]; 0.30-0.65 | 3.27 (2.77-3.77), 2.6 | 0.86, 3.80, 3.5 | -0.93 |
| bf16 | TGV | 31 | 0.55 [0.45, 0.70]; 0.45-0.65 | 0.32 (0.30-0.37), 0.9 | 0.50, 1.36, 1.4 | -0.46 |
| bf16 | shear 60 | 12 | 0.65 [0.55, 0.80]; 0.55-0.70 | 5.15 (4.81-5.45), 3.3 | 0.86, 5.76, 4.9 | -0.98 |

* The TGV beta depends on chi / nu^q with q compatible with 1/2 in both formats (the regular rows at fixed X
  and different (N, omega) agree), but it falls slowly: by 0.1 ... 0.2 per halving of X below X = 2, down to -0.46
  at X = 0.5 (fp16) and 0.35 (bf16), where the shear wave has long stagnated.
* beta = -1/2 is not reached on the regular branch in either format (lowest -0.46 in both); below X = 0.5
  (fp16) / 0.35 (bf16) the regular branch would need sigma > 0.4 ... 1, i.e. larger N than scanned.  The forced
  X0 ratios TGV / shear (0.14 fp16, 0.06 bf16) describe the slope of the fall, not a shifted threshold.
* One law for shear and TGV: rejected.  At the same X the TGV lies above the shear law by +0.24 (fp16) and
  +0.30 (bf16) on average; a pooled Eq. (4) has rms 0.14 / 0.24 against 0.06 for separate fits, and even a free
  TGV factor in X leaves Delta = n ln(rms ratio^2) = 118 (fp16) and 80 (bf16) in favour of the factor model, whose
  factor (0.19, 0.08) is again set by the plateau.

## Result 2: the irregular branch at small sigma is 16-bit round-off

At small sigma the 16-bit TGV either decays too fast (beta up to +3.2) or the mode grows (beta < -1, replicas
lost).  In both formats the boundary moves to larger sigma as X falls: fp16 sigma <= 0.075 (omega >= 1.925) for
X >= 1.41, up to 0.12 at X = 1 and 0.145 at X = 0.5; bf16 up to sigma = 0.4 at X = 0.25.  The over-decaying fp16 TGV rows of Appendix B (chi = 0.3, N <= 32) are at omega >= 1.977,
inside this branch.

`scripts/tgv_diag.py` (batch D, `results/tgv_diag.{json,md}`): 9 irregular configurations (fp16 over-decay
X = 5.66 / 8 / 4, growth X = 2 at N = 48, 64; bf16 over-decay X = 4 N = 12 and X = 0.25 N = 128, growth X = 2
N = 16 and X = 1 N = 32), replicas 0-3:

* 16-bit arithmetic: over-decay +0.29 ... +3.16, growth -2 ... -4 (lost replicas), as in the scan;
* fp64 arithmetic from the same fp16- / bf16-dithered initial state: beta = +0.000 in both windows (|beta| < 5e-4)
  for all 9;
* pure fp64 from the exact state (the scan's reference): rate / (nu |k|^2) = 0.9997 ... 1.0000.

So an ulp-size perturbation does not destabilise BGK at these (N, omega); the irregular branch is produced by the
16-bit arithmetic.

## Result 3 (v9): below X = 0.5 / 0.35, plateau or full stall?

Batches E and F extend the scan to larger N (sigma up to 1) at X = 0.25 ... 0.5 (fp16) and 0.0625 ... 0.354
(bf16), same protocol (`results/tgv_crossover.md`, section v9; plateau b_inf bootstrapped over configurations,
200 resamples, grid capped at 1.2).
In the manuscript's variable chi / sqrt(Kn_Delta) = chi / sqrt(3 nu) = X / sqrt(3).

| format | rows | n | plateau b_inf (16-84 %; 2.5-97.5 %), share at cap | plateau X0 (16-84 %) | min beta (X, N) | rows with beta + 3 s.e. < -1/2 |
|---|---|---|---|---|---|---|
| fp16 | v8 | 36 | 0.78 (0.54-1.02; 0.36-1.20), 0.09 | 0.64 (0.42-1.13) | -0.458 (0.50, 256) | 0 |
| fp16 | v8 + v9 | 38 | 0.60 (0.56-0.71; 0.49-1.02), 0.01 | 0.92 (0.72-1.06) | -0.513 (0.25, 512) | 1 |
| bf16 | v8 | 31 | 0.50 (0.45-0.57; 0.41-0.84), 0.00 | 1.36 (1.04-1.73) | -0.458 (0.35, 128) | 0 |
| bf16 | v8 + v9 | 36 | 1.20 (0.47-1.20; 0.42-1.20), 0.49 | 0.17 (0.16-1.63) | -0.958 (0.0625, 352) | 2 |

* fp16: plateau-like, full stall not excluded.  The new regular rows are X = 0.25 N = 512 (sigma 0.99, beta = -0.513 +- 0.002, late
  window -0.50) and X = 0.5 N = 320 (sigma 0.75, -0.405), which lies above N = 256 (-0.458) at the same X.  They
  pull b_inf down from 0.78 to 0.60 and tighten it (16-84 % 0.56-0.71); full stall (b_inf = 1) is at the edge of
  the 95 % interval (0.49-1.02).  beta crosses -1/2 only just, at X = 0.25 (chi / sqrt(3 nu) = 0.14).  X = 0.25 N = 384 (sigma 0.48) grows (+2.08, late -2.67),
  so at X = 0.25 only the omega ~ 1 configuration is regular.
* bf16: not decided.  Of the 18 new configurations only 3 stay regular: X = 0.25 N = 160 (sigma 0.75, -0.338),
  X = 0.125 N = 256 (sigma 0.99, -0.452) and X = 0.0625 N = 352 (sigma 0.94, -0.958, late -0.89).  The rows down
  to X = 0.125 stay on the v8 plateau (-0.34 ... -0.54); the single row at X = 0.0625 is at full stall and sends
  half of the resamples to the cap, so b_inf is unbounded above (16-84 % 0.47-1.20) and the rms of the bf16 fit
  rises from 0.025 to 0.063.  Rows below -1/2: X = 0.354 N = 112 (-0.536 +- 0.011) and X = 0.0625 N = 352.
* The regular branch closes as X falls.  The largest irregular sigma per X: fp16 0.22 at X = 0.354 (N = 256),
  0.48 at X = 0.25 (N = 384), 0.66 at X = 0.177 (N = 512), all growth; bf16 0.92 ... 0.99 at X = 0.088 ... 0.25 (growth even at omega = 1.01).
  Below X ~ 0.25 (fp16) / 0.35 (bf16) the regular rows are isolated survivors at omega ~ 1, not a branch, so
  the plateau value is measured on a set that thins to one or two rows per X.  Off the regular branch at small
  chi: fp16 3 of the 4 configurations at X <= 0.354 (chi / sqrt(3 nu) <= 0.20), bf16 17 of the 20 at X <= 0.25
  (<= 0.14), all by growth.

## Conclusion

The TGV does not have a shear-like chi*(nu).  Its regular branch (sigma not small) depends on chi / sqrt(nu) as
the shear wave does, but the error grows slowly, to beta = -0.46 at X = 0.5 (fp16) / 0.35 (bf16), instead of
stagnating near X0 = 3.3 / 5.2; at small sigma (fp16 up to sigma = 0.15, bf16 up to 0.4, both at the smallest X) the 16-bit TGV leaves
that branch and decays too fast or grows, which fp64 from the same perturbed state does not do.  The manuscript's
shear-wave threshold should therefore not be stated as covering the TGV.  v9 (Result 3): in fp16 the regular
branch levels off at b_inf = 0.60 (0.56-0.71; 95 % 0.49-1.02) down to X = 0.25; in bf16 the rows down to X = 0.125 stay on the
plateau and one row at X = 0.0625 stalls fully, so plateau and full stall are not separated there.  Figure: `results/fig_tgv_crossover.{pdf,png}`.

