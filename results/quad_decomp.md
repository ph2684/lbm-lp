# Decomposition of the full-to-linear threshold gap (scripts/quad_decomp.py)

Variants (theory_lab.Col, shifted int36, BGK, RNE; same configurations, seeds and initial states): (A) exact-Q, P_i = rnd(rnd(3 c.u) + Q_i) with Q_i in fp64; (C) no mixed rounding, P_i = rnd(rnd(3 c.u) + rnd(rnd(rnd(4.5 c.u) c.u) - b)); (D) P_0, P_2, P_4 = rnd(3 c.u) as with the linear equilibrium; (E) mass sum m and R, drho, rho in fp64; combinations AD, AE, DE, ADE; (B) only Q rounded (fp64 elsewhere).  fp16 rows: S60 (48) and EXT (23); bf16 rows: S60 (12), BX (38 new configurations) and EXT (14).  Configuration bootstrap with the same 200 resampled index sets for every equilibrium (paired intervals for differences); q profiled on -2.5 ... 2.5 (95 % likelihood-ratio interval).

## Fits

X0(1/2) = threshold of chi / sqrt(nu); chi* at omega = 1.5 = X0(q) (1/18)^q.

| prec | rows | n | equilibrium | q (95 % LR) | q boot 16-84 % | X0(1/2) (16-84 %) | rms, q = 1/2 | chi* at omega = 1.5 |
|---|---|---|---|---|---|---|---|---|
| fp16 | S60 | 48 | full | 0.40 [0.35, 0.50] | 0.30-0.66 | 3.26 (2.76-3.77) | 0.080 | 0.768 |
| fp16 | S60 | 48 | (C) no mixed +3 | 0.45 [0.40, 0.50] | 0.40-0.50 | 5.96 (5.67-6.16) | 0.097 | 1.38 |
| fp16 | S60 | 48 | (A) exact-Q | 0.45 [0.40, 0.50] | 0.40-0.50 | 5.86 (5.55-6.1) | 0.108 | 1.35 |
| fp16 | S60 | 48 | (D) P0,2,4 linear | - | - | no threshold (min beta -0.419) | - | - |
| fp16 | S60 | 48 | (E) mass fp64 | 0.40 [0.30, 0.50] | 0.25-0.45 | 4.06 (3.5-4.41) | 0.119 | 0.937 |
| fp16 | S60 | 48 | A+D | - | - | no threshold (min beta -0.446) | - | - |
| fp16 | S60 | 48 | A+E | 0.45 [0.40, 0.45] | 0.35-0.55 | 7.26 (6.86-7.66) | 0.099 | 1.67 |
| fp16 | S60 | 48 | D+E | - | - | no threshold (min beta -0.442) | - | - |
| fp16 | S60 | 48 | A+D+E | - | - | no threshold (min beta -0.253) | - | - |
| fp16 | S60 | 48 | linear | 0.30 [0.25, 0.30] | 0.25-0.31 | 14.5 (13.2-15.5) | 0.227 | 2.42 |
| fp16 | S60 | 48 | (B) only-Q-rounded | - | - | no threshold (min beta -0.000) | - | - |
| fp16 | S60 + EXT | 71 | full | 0.45 [0.40, 0.50] | 0.30-0.66 | 3.26 (2.78-3.74) | 0.067 | 0.77 |
| fp16 | S60 + EXT | 71 | (C) no mixed +3 | 0.45 [0.40, 0.50] | 0.40-0.50 | 5.95 (5.71-6.27) | 0.099 | 1.39 |
| fp16 | S60 + EXT | 71 | (A) exact-Q | 0.45 [0.40, 0.50] | 0.40-0.50 | 5.86 (5.57-6.16) | 0.108 | 1.37 |
| fp16 | S60 + EXT | 71 | (D) P0,2,4 linear | - | - | no threshold (min beta -0.419) | - | - |
| fp16 | S60 + EXT | 71 | (E) mass fp64 | 0.40 [0.30, 0.45] | 0.25-0.45 | 4 (3.56-4.33) | 0.101 | 0.929 |
| fp16 | S60 + EXT | 71 | A+D | - | - | no threshold (min beta -0.446) | - | - |
| fp16 | S60 + EXT | 71 | A+E | 0.40 [0.35, 0.45] | 0.35-0.45 | 6.99 (6.66-7.44) | 0.103 | 1.6 |
| fp16 | S60 + EXT | 71 | D+E | - | - | no threshold (min beta -0.442) | - | - |
| fp16 | S60 + EXT | 71 | A+D+E | - | - | no threshold (min beta -0.253) | - | - |
| fp16 | S60 + EXT | 71 | linear | 0.30 [0.30, 0.30] | 0.25-0.35 | 14 (13.3-14.9) | 0.192 | 2.44 |
| fp16 | S60 + EXT | 71 | (B) only-Q-rounded | - | - | no threshold (min beta -0.000) | - | - |
| bf16 | S60 + BX | 50 | full | 0.50 [0.45, 0.55] | 0.45-0.50 | 4.6 (4.42-4.74) | 0.106 | 1.08 |
| bf16 | S60 + BX | 50 | (C) no mixed +3 | 0.40 [0.35, 0.45] | 0.30-0.45 | 7.71 (7.28-8.06) | 0.153 | 1.66 |
| bf16 | S60 + BX | 50 | (A) exact-Q | 0.35 [0.30, 0.40] | 0.30-0.45 | 7.73 (7.35-8.08) | 0.152 | 1.59 |
| bf16 | S60 + BX | 50 | (D) P0,2,4 linear | 2.50 [0.35, 2.50] | 0.95-2.50 | 0.303 (0.524-2.25) | 0.851 | 0.26 |
| bf16 | S60 + BX | 50 | (E) mass fp64 | 0.70 [0.50, 1.15] | 0.45-0.85 | 4.42 (3.9-4.81) | 0.313 | 1.09 |
| bf16 | S60 + BX | 50 | A+D | 2.50 [0.50, 2.50] | 0.90-2.50 | 0.303 (0.524-2.59) | 0.850 | 0.422 |
| bf16 | S60 + BX | 50 | A+E | 0.40 [0.30, 0.50] | 0.30-0.55 | 8.64 (8.14-9.13) | 0.184 | 1.83 |
| bf16 | S60 + BX | 50 | D+E | - | - | no threshold (min beta -0.494) | - | - |
| bf16 | S60 + BX | 50 | A+D+E | 1.70 [0.40, 2.50] | 0.85-2.50 | 0.415 (0.31-0.918) | 0.199 | 0.0357 |
| bf16 | S60 + BX | 50 | linear | 0.10 [0.05, 0.15] | 0.00-0.25 | 12.1 (11.3-13) | 0.208 | 1.86 |
| bf16 | S60 + BX | 50 | (B) only-Q-rounded | - | - | no threshold (min beta -0.005) | - | - |
| bf16 | S60 + BX + EXT | 64 | full | 0.45 [0.40, 0.50] | 0.40-0.46 | 4.49 (4.27-4.66) | 0.103 | 1.05 |
| bf16 | S60 + BX + EXT | 64 | (C) no mixed +3 | 0.35 [0.35, 0.40] | 0.30-0.45 | 7.53 (7.18-7.89) | 0.153 | 1.6 |
| bf16 | S60 + BX + EXT | 64 | (A) exact-Q | 0.35 [0.30, 0.40] | 0.30-0.40 | 7.57 (7.19-7.94) | 0.155 | 1.61 |
| bf16 | S60 + BX + EXT | 64 | (D) P0,2,4 linear | 2.40 [0.45, 2.50] | 0.85-2.50 | 0.301 (0.303-2.05) | 0.754 | 0.184 |
| bf16 | S60 + BX + EXT | 64 | (E) mass fp64 | 0.65 [0.45, 0.90] | 0.45-0.75 | 4.34 (3.87-4.71) | 0.279 | 1.04 |
| bf16 | S60 + BX + EXT | 64 | A+D | 2.00 [0.55, 2.50] | 0.80-2.50 | 0.301 (0.448-2.49) | 0.753 | 0.358 |
| bf16 | S60 + BX + EXT | 64 | A+E | 0.35 [0.30, 0.40] | 0.25-0.45 | 8.36 (7.92-8.83) | 0.179 | 1.75 |
| bf16 | S60 + BX + EXT | 64 | D+E | - | - | no threshold (min beta -0.494) | - | - |
| bf16 | S60 + BX + EXT | 64 | A+D+E | 0.95 [0.30, 2.50] | 0.69-1.35 | 0.516 (0.324-0.898) | 0.188 | 0.1 |
| bf16 | S60 + BX + EXT | 64 | linear | 0.15 [0.15, 0.20] | 0.10-0.25 | 11.3 (10.8-11.9) | 0.214 | 1.91 |
| bf16 | S60 + BX + EXT | 64 | (B) only-Q-rounded | - | - | no threshold (min beta -0.005) | - | - |

## Attribution of the shift

d ln X0 = ln X0(1/2)[to] - ln X0(1/2)[from] (positive: threshold raised), with the paired bootstrap 95 % interval; share = d ln X0 / total (full -> linear).  d q likewise (free-q fits).

| prec | rows | step | from -> to | d ln X0 (95 %) | share | d q (95 %) |
|---|---|---|---|---|---|---|
| fp16 | S60 | mixed rounding of 4.5 c.u + 3 | full -> (C) no mixed +3 | +0.605 [+0.381, +0.894] | 0.41 | +0.05 [-0.45, +0.25] |
| fp16 | S60 | Q's own roundings | (C) no mixed +3 -> (A) exact-Q | -0.017 [-0.067, +0.017] | -0.01 | +0.00 [-0.05, +0.05] |
| fp16 | S60 | all roundings inside Q (A) | full -> (A) exact-Q | +0.587 [+0.364, +0.855] | 0.39 | +0.05 [-0.45, +0.25] |
| fp16 | S60 | mass sum fp64 (E alone) | full -> (E) mass fp64 | +0.220 [+0.007, +0.390] | 0.15 | +0.00 [-0.55, +0.20] |
| fp16 | S60 | mass sum fp64, after A | (A) exact-Q -> A+E | +0.215 [+0.101, +0.338] | 0.14 | +0.00 [-0.15, +0.15] |
| fp16 | S60 | remainder: the Q values themselves (exact), absent in linear | A+E -> linear | +0.689 [+0.542, +0.852] | 0.46 | -0.15 [-0.30, -0.05] |
| fp16 | S60 | total | full -> linear | +1.491 [+1.206, +1.790] | 1.00 | -0.10 [-0.60, +0.10] |
| fp16 | S60 | P0, P2, P4 linear (D alone; breaks mass conservation) | full -> (D) P0,2,4 linear | no threshold in one of the two | - | - |
| fp16 | S60 | P0, P2, P4 linear, after A (breaks mass conservation) | (A) exact-Q -> A+D | no threshold in one of the two | - | - |
| fp16 | S60 | P0, P2, P4 linear, after A+E (breaks mass conservation) | A+E -> A+D+E | no threshold in one of the two | - | - |
| fp16 | S60 + EXT | mixed rounding of 4.5 c.u + 3 | full -> (C) no mixed +3 | +0.601 [+0.382, +0.845] | 0.41 | +0.00 [-0.45, +0.25] |
| fp16 | S60 + EXT | Q's own roundings | (C) no mixed +3 -> (A) exact-Q | -0.016 [-0.054, +0.009] | -0.01 | +0.00 [-0.05, +0.05] |
| fp16 | S60 + EXT | all roundings inside Q (A) | full -> (A) exact-Q | +0.585 [+0.370, +0.841] | 0.40 | +0.00 [-0.45, +0.25] |
| fp16 | S60 + EXT | mass sum fp64 (E alone) | full -> (E) mass fp64 | +0.205 [+0.048, +0.370] | 0.14 | -0.05 [-0.60, +0.15] |
| fp16 | S60 + EXT | mass sum fp64, after A | (A) exact-Q -> A+E | +0.176 [+0.086, +0.282] | 0.12 | -0.05 [-0.20, +0.10] |
| fp16 | S60 + EXT | remainder: the Q values themselves (exact), absent in linear | A+E -> linear | +0.694 [+0.566, +0.819] | 0.48 | -0.10 [-0.25, +0.00] |
| fp16 | S60 + EXT | total | full -> linear | +1.455 [+1.207, +1.706] | 1.00 | -0.15 [-0.60, +0.05] |
| fp16 | S60 + EXT | P0, P2, P4 linear (D alone; breaks mass conservation) | full -> (D) P0,2,4 linear | no threshold in one of the two | - | - |
| fp16 | S60 + EXT | P0, P2, P4 linear, after A (breaks mass conservation) | (A) exact-Q -> A+D | no threshold in one of the two | - | - |
| fp16 | S60 + EXT | P0, P2, P4 linear, after A+E (breaks mass conservation) | A+E -> A+D+E | no threshold in one of the two | - | - |
| bf16 | S60 + BX | mixed rounding of 4.5 c.u + 3 | full -> (C) no mixed +3 | +0.516 [+0.400, +0.619] | 0.53 | -0.10 [-0.25, +0.05] |
| bf16 | S60 + BX | Q's own roundings | (C) no mixed +3 -> (A) exact-Q | +0.002 [-0.021, +0.028] | 0.00 | -0.05 [-0.05, +0.05] |
| bf16 | S60 + BX | all roundings inside Q (A) | full -> (A) exact-Q | +0.518 [+0.405, +0.623] | 0.53 | -0.15 [-0.25, +0.05] |
| bf16 | S60 + BX | mass sum fp64 (E alone) | full -> (E) mass fp64 | -0.041 [-0.239, +0.082] | -0.04 | +0.20 [-0.15, +0.55] |
| bf16 | S60 + BX | mass sum fp64, after A | (A) exact-Q -> A+E | +0.111 [+0.047, +0.167] | 0.11 | +0.05 [-0.05, +0.20] |
| bf16 | S60 + BX | remainder: the Q values themselves (exact), absent in linear | A+E -> linear | +0.340 [+0.203, +0.603] | 0.35 | -0.30 [-0.55, -0.10] |
| bf16 | S60 + BX | total | full -> linear | +0.970 [+0.802, +1.236] | 1.00 | -0.40 [-0.55, -0.10] |
| bf16 | S60 + BX | P0, P2, P4 linear (D alone; breaks mass conservation) | full -> (D) P0,2,4 linear | -2.720 [-2.746, -0.157] | -2.80 | +2.00 [-0.59, +2.05] |
| bf16 | S60 + BX | P0, P2, P4 linear, after A (breaks mass conservation) | (A) exact-Q -> A+D | -3.238 [-3.272, -0.502] | -3.34 | +2.15 [-0.45, +2.25] |
| bf16 | S60 + BX | P0, P2, P4 linear, after A+E (breaks mass conservation) | A+E -> A+D+E | -3.034 [-3.386, -1.889] | -3.13 | +1.30 [+0.15, +2.15] |
| bf16 | S60 + BX + EXT | mixed rounding of 4.5 c.u + 3 | full -> (C) no mixed +3 | +0.518 [+0.418, +0.631] | 0.56 | -0.10 [-0.20, +0.05] |
| bf16 | S60 + BX + EXT | Q's own roundings | (C) no mixed +3 -> (A) exact-Q | +0.005 [-0.018, +0.027] | 0.01 | +0.00 [-0.05, +0.00] |
| bf16 | S60 + BX + EXT | all roundings inside Q (A) | full -> (A) exact-Q | +0.523 [+0.427, +0.645] | 0.56 | -0.10 [-0.20, +0.00] |
| bf16 | S60 + BX + EXT | mass sum fp64 (E alone) | full -> (E) mass fp64 | -0.034 [-0.217, +0.109] | -0.04 | +0.20 [-0.05, +0.45] |
| bf16 | S60 + BX + EXT | mass sum fp64, after A | (A) exact-Q -> A+E | +0.100 [+0.051, +0.143] | 0.11 | +0.00 [-0.05, +0.10] |
| bf16 | S60 + BX + EXT | remainder: the Q values themselves (exact), absent in linear | A+E -> linear | +0.304 [+0.207, +0.430] | 0.33 | -0.20 [-0.35, -0.05] |
| bf16 | S60 + BX + EXT | total | full -> linear | +0.926 [+0.798, +1.064] | 1.00 | -0.30 [-0.40, -0.15] |
| bf16 | S60 + BX + EXT | P0, P2, P4 linear (D alone; breaks mass conservation) | full -> (D) P0,2,4 linear | -2.700 [-2.739, -0.427] | -2.92 | +1.95 [-0.45, +2.10] |
| bf16 | S60 + BX + EXT | P0, P2, P4 linear, after A (breaks mass conservation) | (A) exact-Q -> A+D | -3.223 [-3.278, -0.620] | -3.48 | +1.65 [-0.45, +2.20] |
| bf16 | S60 + BX + EXT | P0, P2, P4 linear, after A+E (breaks mass conservation) | A+E -> A+D+E | -2.785 [-3.354, -1.831] | -3.01 | +0.60 [+0.05, +1.75] |

## Paired beta differences (replica means per configuration, window [0.2, 1])

d = beta_X - beta_Y; configuration-bootstrap 95 % interval of the mean; sign-flip permutation test and Wilcoxon signed-rank over configurations; configurations with |d| > 3 s.e. (replica s.e.).

| prec | rows | X - Y | configs | mean d (95 %) | median d | d > 3 s.e. | d < -3 s.e. | p sign-flip | p Wilcoxon |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | S60 | (C) no mixed +3 - full | 48 | -0.146 [-0.213, -0.087] | -0.023 | 1 | 29 | 0 | 3.6e-08 |
| fp16 | S60 | (A) exact-Q - full | 48 | -0.141 [-0.205, -0.084] | -0.028 | 0 | 29 | 0 | 2.1e-08 |
| fp16 | S60 | (D) P0,2,4 linear - full | 48 | +0.198 [+0.145, +0.257] | +0.143 | 43 | 5 | 0 | 1.4e-08 |
| fp16 | S60 | (E) mass fp64 - full | 48 | -0.089 [-0.119, -0.059] | -0.052 | 2 | 25 | 0 | 4e-07 |
| fp16 | S60 | A+D - full | 48 | +0.195 [+0.143, +0.253] | +0.132 | 42 | 5 | 0 | 2.4e-08 |
| fp16 | S60 | A+E - full | 48 | -0.226 [-0.310, -0.144] | -0.078 | 1 | 28 | 0 | 2.5e-07 |
| fp16 | S60 | D+E - full | 48 | +0.186 [+0.127, +0.251] | +0.141 | 36 | 3 | 0 | 1.4e-07 |
| fp16 | S60 | A+D+E - full | 48 | +0.186 [+0.124, +0.255] | +0.125 | 35 | 5 | 0 | 3.3e-07 |
| fp16 | S60 | linear - full | 48 | -0.480 [-0.584, -0.377] | -0.561 | 1 | 40 | 0 | 3.3e-09 |
| fp16 | S60 | (B) only-Q-rounded - full | 48 | +0.148 [+0.092, +0.214] | +0.064 | 34 | 5 | 0 | 2.2e-07 |
| fp16 | S60 | (A) exact-Q - linear | 48 | +0.339 [+0.245, +0.436] | +0.175 | 33 | 3 | 0 | 2e-08 |
| fp16 | S60 | A+D - linear | 48 | +0.675 [+0.557, +0.791] | +0.814 | 45 | 3 | 0 | 3.1e-09 |
| fp16 | S60 | A+E - linear | 48 | +0.254 [+0.169, +0.347] | +0.092 | 21 | 2 | 0 | 7.1e-08 |
| fp16 | S60 | A+D+E - linear | 48 | +0.666 [+0.536, +0.791] | +0.881 | 42 | 0 | 0 | 2.1e-09 |
| fp16 | S60 | (C) no mixed +3 - (A) exact-Q | 48 | -0.006 [-0.020, +0.006] | +0.001 | 1 | 0 | 0.47 | 0.44 |
| fp16 | S60 | A+E - (A) exact-Q | 48 | -0.085 [-0.129, -0.045] | -0.015 | 2 | 14 | 7e-05 | 0.00027 |
| bf16 | S60 + BX | (C) no mixed +3 - full | 50 | -0.254 [-0.306, -0.200] | -0.231 | 1 | 36 | 0 | 2.8e-09 |
| bf16 | S60 + BX | (A) exact-Q - full | 50 | -0.254 [-0.308, -0.201] | -0.220 | 1 | 37 | 0 | 2.4e-09 |
| bf16 | S60 + BX | (D) P0,2,4 linear - full | 50 | +0.223 [+0.003, +0.505] | +0.039 | 23 | 17 | 0.096 | 0.26 |
| bf16 | S60 + BX | (E) mass fp64 - full | 50 | +0.040 [-0.036, +0.124] | -0.002 | 14 | 10 | 0.34 | 0.75 |
| bf16 | S60 + BX | A+D - full | 50 | +0.169 [-0.055, +0.444] | -0.027 | 18 | 18 | 0.21 | 0.87 |
| bf16 | S60 + BX | A+E - full | 50 | -0.311 [-0.378, -0.245] | -0.246 | 1 | 38 | 0 | 3.4e-09 |
| bf16 | S60 + BX | D+E - full | 50 | +0.298 [+0.218, +0.377] | +0.279 | 34 | 4 | 0 | 2.3e-07 |
| bf16 | S60 + BX | A+D+E - full | 50 | +0.243 [+0.164, +0.320] | +0.217 | 35 | 6 | 0 | 2.2e-06 |
| bf16 | S60 + BX | linear - full | 50 | -0.470 [-0.549, -0.390] | -0.582 | 2 | 44 | 0 | 1.6e-09 |
| bf16 | S60 + BX | (B) only-Q-rounded - full | 50 | +0.386 [+0.305, +0.471] | +0.289 | 49 | 0 | 0 | 7.6e-10 |
| bf16 | S60 + BX | (A) exact-Q - linear | 50 | +0.216 [+0.153, +0.285] | +0.159 | 25 | 2 | 0 | 1.8e-08 |
| bf16 | S60 + BX | A+D - linear | 50 | +0.639 [+0.412, +0.906] | +0.442 | 37 | 4 | 0 | 6.3e-08 |
| bf16 | S60 + BX | A+E - linear | 50 | +0.159 [+0.103, +0.219] | +0.058 | 16 | 2 | 0 | 8.4e-08 |
| bf16 | S60 + BX | A+D+E - linear | 50 | +0.713 [+0.622, +0.801] | +0.828 | 47 | 1 | 0 | 9.1e-10 |
| bf16 | S60 + BX | (C) no mixed +3 - (A) exact-Q | 50 | +0.001 [-0.011, +0.012] | +0.000 | 0 | 1 | 0.93 | 0.97 |
| bf16 | S60 + BX | A+E - (A) exact-Q | 50 | -0.057 [-0.083, -0.029] | -0.018 | 0 | 6 | 0.00011 | 3.7e-05 |

## BGK at fixed omega: N scans (U = 0.01, N grid of the TRT scans)

chi*_h = x0 of beta = -1/(1 + (chi_h/x0)^p) over the N scan, chi_h = nu k_h^2 / eps_u (as the TRT table); model-free = chi_h where beta first falls to -1/2 coming from large chi_h (log interpolation; fp16 at omega = 1.9 is not monotone at small chi_h, see the rows).  TRT columns: chi*_h at omega = 1.5 for sigma_m = 0.1 / 0.5 / 1 (full: block decouple of results/theory_runs.jsonl; A: results/quad_control.md; linear: results/lineq_crossover_fit.json).  Global = X0(q) nu^q from the free-q fit (fp16 S60 + EXT, bf16 S60 + BX + EXT), in the analytic chi; BGK fit in chi for comparison.

| prec | omega | equilibrium | rows | chi*_h BGK (p) | model-free | TRT 0.1 / 0.5 / 1 | chi* BGK (chi) | global fit chi* |
|---|---|---|---|---|---|---|---|---|
| fp16 | 1.5 | full | 14 | 0.594 (2.50) | 0.66 | 0.384 / 0.6 / 0.825 | 0.594 | 0.77 |
| fp16 | 1.5 | (A) exact-Q | 14 | 1.28 (6.00) | 1.27 | 0.642 / 1.29 / 1.28 | 1.28 | 1.37 |
| fp16 | 1.5 | linear | 14 | 2.28 (6.00) | 2.22 | 1.66 / 2.3 / 2.1 | 2.29 | 2.44 |
| fp16 | 1.9 | full | 14 | 0.015 (6.00) | 0.33 | - | 0.015 | 0.336 |
| fp16 | 1.9 | (A) exact-Q | 14 | 0.0921 (0.30) | 0.566 | - | 0.0929 | 0.596 |
| fp16 | 1.9 | linear | 14 | 1.78 (6.00) | 1.8 | - | 1.8 | 1.4 |
| bf16 | 1.5 | full | 13 | 1.02 (3.60) | 1.08 | 0.57 / 1.17 / 1.48 | 1.02 | 1.05 |
| bf16 | 1.5 | (A) exact-Q | 13 | 1.78 (6.00) | 1.78 | 1.34 / 1.79 / 1.67 | 1.79 | 1.61 |
| bf16 | 1.5 | linear | 13 | 2 (6.00) | 1.94 | 1.57 / 1.99 / 1.87 | 2.02 | 1.91 |
| bf16 | 1.9 | full | 13 | 0.421 (1.39) | 0.466 | - | 0.429 | 0.456 |
| bf16 | 1.9 | (A) exact-Q | 13 | 0.772 (4.20) | 0.818 | - | 0.797 | 0.843 |
| bf16 | 1.9 | linear | 13 | 1.13 (6.00) | 1.04 | - | 1.19 | 1.45 |

| prec | omega | N | chi | beta full | beta A | beta linear |
|---|---|---|---|---|---|---|
| fp16 | 1.5 | 8 | 70.2 | +0.0013 | +0.0022 | -0.0008 |
| fp16 | 1.5 | 12 | 31.2 | +0.0011 | -0.0016 | +0.0004 |
| fp16 | 1.5 | 16 | 17.5 | -0.0022 | -0.0002 | +0.0019 |
| fp16 | 1.5 | 24 | 7.8 | -0.0054 | +0.0055 | -0.0003 |
| fp16 | 1.5 | 32 | 4.39 | +0.0077 | -0.0063 | +0.0159 |
| fp16 | 1.5 | 36 | 3.47 | +0.0193 | +0.0013 | -0.0061 |
| fp16 | 1.5 | 40 | 2.81 | +0.0213 | +0.0009 | -0.0435 |
| fp16 | 1.5 | 44 | 2.32 | +0.0097 | -0.0236 | -0.3498 |
| fp16 | 1.5 | 48 | 1.95 | -0.0108 | -0.0571 | -0.9816 |
| fp16 | 1.5 | 52 | 1.66 | -0.0565 | -0.1762 | -1.0000 |
| fp16 | 1.5 | 56 | 1.43 | -0.0950 | -0.1984 | -1.0000 |
| fp16 | 1.5 | 64 | 1.1 | -0.1935 | -0.8819 | -1.0000 |
| fp16 | 1.5 | 96 | 0.487 | -0.6836 | -0.9663 | -1.0000 |
| fp16 | 1.5 | 128 | 0.274 | -0.7713 | -0.9953 | -1.0000 |
| fp16 | 1.9 | 8 | 11.1 | +0.0115 | +0.0128 | +0.0090 |
| fp16 | 1.9 | 12 | 4.93 | +0.0156 | +0.0215 | +0.0187 |
| fp16 | 1.9 | 16 | 2.77 | +0.0086 | +0.0033 | +0.0088 |
| fp16 | 1.9 | 24 | 1.23 | -0.0310 | -0.0739 | -0.9664 |
| fp16 | 1.9 | 32 | 0.693 | -0.1663 | -0.3937 | -0.9988 |
| fp16 | 1.9 | 36 | 0.547 | -0.2032 | -0.5190 | -1.0000 |
| fp16 | 1.9 | 40 | 0.443 | -0.2891 | -0.6237 | -0.9992 |
| fp16 | 1.9 | 44 | 0.366 | -0.3002 | -0.6783 | -0.9998 |
| fp16 | 1.9 | 48 | 0.308 | -0.6389 | -0.7130 | -1.0000 |
| fp16 | 1.9 | 52 | 0.262 | -0.3776 | -0.7248 | -0.9999 |
| fp16 | 1.9 | 56 | 0.226 | +0.9463 | -0.7567 | -1.0000 |
| fp16 | 1.9 | 64 | 0.173 | +0.8888 | -0.7713 | -1.0000 |
| fp16 | 1.9 | 96 | 0.077 | +0.0771 | +0.3183 | -1.0000 |
| fp16 | 1.9 | 128 | 0.0433 | +0.1355 | -0.2215 | -1.0000 |
| bf16 | 1.5 | 8 | 8.77 | +0.0089 | +0.0152 | +0.0139 |
| bf16 | 1.5 | 12 | 3.9 | +0.0130 | -0.0091 | +0.0068 |
| bf16 | 1.5 | 14 | 2.86 | +0.0024 | -0.0105 | -0.1687 |
| bf16 | 1.5 | 16 | 2.19 | -0.0286 | -0.0114 | -0.2061 |
| bf16 | 1.5 | 18 | 1.73 | -0.1137 | -0.5861 | -0.8298 |
| bf16 | 1.5 | 20 | 1.4 | -0.1802 | -0.9991 | -1.0000 |
| bf16 | 1.5 | 22 | 1.16 | -0.4110 | -0.9959 | -1.0000 |
| bf16 | 1.5 | 24 | 0.975 | -0.6331 | -0.9992 | -1.0000 |
| bf16 | 1.5 | 32 | 0.548 | -0.7859 | -0.9998 | -1.0000 |
| bf16 | 1.5 | 48 | 0.244 | -0.8447 | -0.9902 | -1.0000 |
| bf16 | 1.5 | 64 | 0.137 | -0.9003 | -0.9341 | -1.0000 |
| bf16 | 1.5 | 96 | 0.0609 | -1.0721 | -0.9504 | -1.0000 |
| bf16 | 1.5 | 128 | 0.0343 | -1.0203 | -1.0003 | -1.0000 |
| bf16 | 1.9 | 8 | 1.39 | -0.0118 | -0.0381 | -0.2879 |
| bf16 | 1.9 | 12 | 0.616 | -0.2804 | -0.7990 | -0.9904 |
| bf16 | 1.9 | 14 | 0.452 | -0.5408 | -0.8781 | -0.9999 |
| bf16 | 1.9 | 16 | 0.346 | -0.6459 | -0.9367 | -0.9976 |
| bf16 | 1.9 | 18 | 0.274 | -0.7982 | -0.8675 | -0.9985 |
| bf16 | 1.9 | 20 | 0.222 | -0.7824 | -0.8496 | -0.9967 |
| bf16 | 1.9 | 22 | 0.183 | -0.7177 | -0.8222 | -0.9999 |
| bf16 | 1.9 | 24 | 0.154 | -0.7973 | -0.8674 | -0.9980 |
| bf16 | 1.9 | 32 | 0.0866 | -0.7430 | -0.9119 | -0.9996 |
| bf16 | 1.9 | 48 | 0.0385 | -0.5293 | -0.9737 | -1.0002 |
| bf16 | 1.9 | 64 | 0.0216 | -1.0604 | -0.5673 | -1.0000 |
| bf16 | 1.9 | 96 | 0.00962 | -1.0152 | -0.9855 | -1.0000 |
| bf16 | 1.9 | 128 | 0.00541 | -1.0042 | -1.0223 | -1.0000 |

