# v13c G: three decay times (BF16, U 0.08)

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


| blk | chi | N_x | coll | theta_rms(1) | theta_rms(3) | slope [0.05, 0.3] | slope [0.3, 1] | slope [1, 3] (reg. <= 1.2) | V(3)/V(1) (reg. <= 1.25) | V_rms / (U A(t)) at 1, 2, 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| C | 0.01 | 1 | proj/bgk | 0.431 | 1.69 | 1.26 | 1.41 | 1.24 | 1.12 | 0.00845, 0.0252, 0.0703 |
| G | 0.01 | 1 | proj/bgk | 0.518 | 2.15 | 1.42 | 1.5 | 1.28 | 1.1 | 0.0109, 0.0326, 0.0888 |
| C | 0.01 | 1 | std/bgk | 2.66 | 10.7 | 1.44 | 1.38 | 1.27 | 1.25 | 0.053, 0.169, 0.489 |
| G | 0.01 | 1 | std/bgk | 2.42 | 9.9 | 1.36 | 1.39 | 1.28 | 1.14 | 0.0499, 0.159, 0.423 |
| G | 0.01 | 1 | std/l4 | 0.664 | 2.33 | 1.46 | 1.47 | 1.13 | 0.952 | 0.0125, 0.0327, 0.0878 |
| G | 0.01 | 16 | std/bgk | 0.529 | 2.04 | 1.38 | 1.38 | 1.2 | 1.01 | 0.0111, 0.0305, 0.0829 |
| C | 0.03 | 1 | proj/bgk | 0.213 | 0.86 | 1.43 | 1.34 | 1.25 | 1.1 | 0.00725, 0.0216, 0.0589 |
| G | 0.03 | 1 | proj/bgk | 0.223 | 0.935 | 1.31 | 1.57 | 1.29 | 1.12 | 0.00802, 0.0235, 0.0667 |
| C | 0.03 | 1 | std/bgk | 1.14 | 4.7 | 1.28 | 1.36 | 1.28 | 1.13 | 0.0415, 0.124, 0.346 |
| G | 0.03 | 1 | std/bgk | 1.02 | 4.48 | 1.08 | 1.39 | 1.31 | 1.22 | 0.0383, 0.115, 0.345 |
| G | 0.03 | 1 | std/l4 | 0.296 | 1.02 | 1.46 | 1.34 | 1.12 | 1.04 | 0.0091, 0.0249, 0.0701 |
| G | 0.03 | 16 | std/bgk | 0.252 | 0.962 | 0.945 | 1.38 | 1.22 | 1.03 | 0.00848, 0.0249, 0.0644 |
| C | 0.1 | 1 | proj/bgk | 0.209 | 0.747 | 1.34 | 1.27 | 1.17 | 1.06 | 0.00769, 0.0211, 0.0596 |
| G | 0.1 | 1 | proj/bgk | 0.211 | 0.77 | 1.42 | 1.35 | 1.18 | 1.07 | 0.00775, 0.0219, 0.0608 |
| C | 0.1 | 1 | std/bgk | 0.906 | 3.47 | 1.12 | 1.35 | 1.23 | 1.13 | 0.0336, 0.0953, 0.278 |
| G | 0.1 | 1 | std/bgk | 0.722 | 2.72 | 1.01 | 1.33 | 1.22 | 1.18 | 0.0258, 0.078, 0.222 |
| G | 0.1 | 1 | std/l4 | 0.982 | 3.66 | 1.51 | 1.27 | 1.2 | 1.07 | 0.0368, 0.105, 0.29 |
| G | 0.1 | 16 | std/bgk | 9.64 | 12.3 | 2.94 | 1.23 | 0.276 | 1.22 | 0.0395, 0.13, 0.354 |
