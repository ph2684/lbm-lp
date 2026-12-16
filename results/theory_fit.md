# Collapse of the RNE stall on ghost variables (scripts/theory_fit.py)

beta = -1 / (1 + (x / x0)^p) fitted to the column runs of scripts/theory_runs.py.  D_OU = [sigma (2 - sigma)]^-1/2 (sigma = 2 - omega) is the predicted rms ghost amplitude (ulp); gP, gQ the measured ones, g = sqrt(gP^2 + gQ^2).

## crossover (54 rows)

| x | q (95 %) | x0 | p | rms | AIC |
|---|---|---|---|---|---|
| chi | - | 0.478 | 1.55 | 0.267 | -138.5 |
| chi / sqrt(nu) | - | 4.25 | 3.25 | 0.101 | -243.6 |
| chi D_OU | - | 1.08 | 3.15 | 0.125 | -220.5 |
| chi gP | - | 0.733 | 2.17 | 0.061 | -298.5 |
| chi gQ | - | 0.854 | 2.04 | 0.057 | -305.9 |
| chi g | - | 1.13 | 2.09 | 0.058 | -303.5 |
| chi nu^-q | -0.50 [-0.50, -0.45] | 4.25 | 3.25 | 0.101 | -241.6 |
| chi g^q | +0.85 [+0.75, +0.95] | 1.05 | 2.29 | 0.054 | -308.7 |

## all (266 rows)

| x | q (95 %) | x0 | p | rms | AIC |
|---|---|---|---|---|---|
| chi | - | 0.398 | 1.22 | 0.250 | -733.5 |
| chi / sqrt(nu) | - | 3.21 | 1.50 | 0.218 | -806.1 |
| chi D_OU | - | 0.78 | 1.60 | 0.217 | -809.9 |
| chi gP | - | 0.656 | 1.45 | 0.171 | -934.4 |
| chi gQ | - | 0.72 | 1.30 | 0.175 | -924.7 |
| chi g | - | 0.978 | 1.36 | 0.172 | -933.2 |
| chi nu^-q | -0.40 [-0.45, -0.35] | 2.17 | 1.59 | 0.214 | -813.2 |
| chi g^q | +0.75 [+0.70, +0.85] | 0.793 | 1.54 | 0.164 | -954.2 |
| chi sqrt(D_OU(sigma)^2 + D_OU(sigma_m)^2) | - | 1.18 | 1.69 | 0.205 | -839.8 |

## Out of sample: interventions predicted from the base crossover fit

chi / sqrt(nu) cannot see an intervention at fixed (N, nu); chi g uses the ghost amplitude measured in the intervened run.

| block | rows | rms chi / sqrt(nu) | rms chi g | rms beta = beta(base) |
|---|---|---|---|---|
| noise | 36 | 0.338 | 0.095 | 0.305 |
| trt | 38 | 0.276 | 0.245 | 0.465 |

## Decoupling the ghost rate from nu (TRT, block decouple)

Fixed nu (omega), N = 8 ... 128 scans chi; chi* = x0 of beta = -1/(1 + (chi/x0)^p).  D = sqrt(D_OU(sigma)^2 + D_OU(sigma_m)^2); g = median measured sqrt(gP^2 + gQ^2) over rows with -0.8 <= beta <= -0.2.

| prec | omega | sigma_m | rows | chi* | p | chi* D | chi* g |
|---|---|---|---|---|---|---|---|
| bf16 | 1.5 | 0.02 | 9 | 0.395 | 1.42 | 2.03 | 0.90 |
| bf16 | 1.5 | 0.1 | 9 | 0.57 | 1.54 | 1.47 | 1.13 |
| bf16 | 1.5 | 0.5 | 9 | 1.17 | 3.57 | 1.91 | 1.08 |
| bf16 | 1.5 | 1.0 | 9 | 1.48 | 6.00 | 2.27 | nan |
| bf16 | 1.9 | 0.02 | 9 | 0.197 | 1.44 | 1.09 | 1.01 |
| bf16 | 1.9 | 0.1 | 9 | 0.296 | 0.83 | 0.96 | 1.10 |
| bf16 | 1.9 | 0.5 | 9 | 0.59 | 1.17 | 1.52 | 1.02 |
| bf16 | 1.9 | 1.0 | 9 | 0.63 | 2.38 | 1.58 | 0.79 |
| fp16 | 1.5 | 0.02 | 9 | 0.333 | 1.74 | 1.72 | 0.81 |
| fp16 | 1.5 | 0.1 | 9 | 0.384 | 1.81 | 0.99 | 0.79 |
| fp16 | 1.5 | 0.5 | 9 | 0.6 | 2.23 | 0.98 | 0.61 |
| fp16 | 1.5 | 1.0 | 9 | 0.825 | 2.37 | 1.26 | 0.60 |
| fp16 | 1.9 | 0.02 | 6 | 0.169 | 2.04 | 0.94 | 0.94 |
| fp16 | 1.9 | 0.1 | 7 | 0.015 | 0.43 | 0.05 | 0.05 |
| fp16 | 1.9 | 0.5 | 6 | 0.621 | 6.00 | 1.60 | 1.06 |
| fp16 | 1.9 | 1.0 | 9 | 0.189 | 0.60 | 0.47 | 0.22 |
