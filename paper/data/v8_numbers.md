# Derived numbers of the v8 manuscript (paper/scripts/v8_numbers.py)

## FTCS control, first-difference form, 16-bit RNE, row by row

* 138 rows; stagnating (beta < -0.5): 75, all beta = -1.0000 or below, chi up to 0.3000 (28 rows at that chi)
* decaying: 63, chi from 0.9496, beta -0.222 ... +0.261; rows strictly between: 0
* 0.95 <= chi < 1: 13 rows, median beta +0.186
* nu 0.000182 ... 0.406; a step anywhere in the gap allows |q| up to ln(0.95/0.30) / ln(nu range) = 0.15

## Range shift by 2^10 (results/second_var.md, block X)

* pairs 92: sum z^2 = 138.5, rms z = 1.23, upper-tail P = 0.001 (Wilson-Hilferty); |z| > 3: 3 (shear N=32 omega=1.99 z=-3.4, shear N=64 omega=1.941 z=-3.3, shear N=48 omega=1.322 z=+3.1)
* omega < 1.98 only: 72 pairs, rms z 1.16, mean z -0.03
* mean z over all pairs +0.05

## Unshifted storage (results/mechanism_fit.json, block i1)

Shifted storage keeps G = 36(f - w); unshifted keeps 36 f, so the diagonal population is about 1 and its ulp is about 2 eps_u, against 2 eps_u |G_diag| = 2 eps_u 3|u| for the shifted deviation.  u_t = U e^-0.6 is the crest velocity in the middle of the fit window.  q_ulp = size of the quadratic term 3 U^2 of the diagonal equilibrium at the crest, |u| = U, in units of 2 eps_u times the stored value (U / (2 eps_u) shifted, 3 U^2 / (2 eps_u) unshifted).  g_st = g in units of 2 eps_u times the stored value (= g, shifted; g 3 u_t, unshifted).  chi_bg = 3 U chi_h, the decrement per step in ulp of the stored background (single-field variable).

| prec | omega | N | chi_h | chi_bg | beta shifted | beta unshifted (s.d.) | finite | g shifted | g_st unshifted | q_ulp shifted / unshifted | mass drift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 1.5 | 16 | 17.3 | 0.52 | -0.00 | -0.25 (0.13) | 16 | 3.67 | 1.03 | 10.24 / 0.307 | 0.053 |
| fp16 | 1.5 | 32 | 4.37 | 0.131 | +0.01 | -0.94 (0.11) | 16 | 1.63 | 0.52 | 10.24 / 0.307 | 0.017 |
| fp16 | 1.5 | 64 | 1.1 | 0.0329 | -0.19 | -0.90 (0.12) | 16 | 1.45 | 0.63 | 10.24 / 0.307 | 0.031 |
| fp16 | 1.8 | 16 | 5.77 | 0.173 | +0.01 | -0.52 (0.18) | 16 | 2.76 | 1.27 | 10.24 / 0.307 | 0.082 |
| fp16 | 1.8 | 32 | 1.46 | 0.0437 | -0.05 | -0.61 (0.13) | 16 | 2.68 | 1.13 | 10.24 / 0.307 | 0.098 |
| fp16 | 1.8 | 64 | 0.365 | 0.011 | -0.56 | -0.67 (0.34) | 16 | 2.16 | 1.12 | 10.24 / 0.307 | 0.13 |
| fp16 | 1.9 | 16 | 2.73 | 0.082 | +0.01 | -0.16 (0.16) | 16 | 4.27 | 3.14 | 10.24 / 0.307 | 0.11 |
| fp16 | 1.9 | 32 | 0.69 | 0.0207 | -0.17 | +0.05 (0.29) | 16 | 3.77 | 2.99 | 10.24 / 0.307 | 0.14 |
| fp16 | 1.9 | 64 | 0.173 | 0.00519 | +0.83 | +0.49 (0.54) | 16 | 3.67 | 2.72 | 10.24 / 0.307 | 0.15 |
| fp16 | 1.99 | 16 | 0.261 | 0.00783 | +0.02 | +0.27 (0.58) | 5 | 12.65 | 9.33 | 10.24 / 0.307 | 0.17 |
| fp16 | 1.99 | 32 | 0.0659 | 0.00198 | -0.50 | - | 0 | 9.31 | 11.44 | 10.24 / 0.307 | 0.23 |
| fp16 | 1.99 | 64 | 0.0165 | 0.000496 | -0.70 | - | 0 | 14.62 | 11.12 | 10.24 / 0.307 | 3.2 |
| bf16 | 1.5 | 16 | 2.17 | 0.065 | -0.02 | -0.97 (0.12) | 16 | 1.65 | 0.20 | 1.28 / 0.038 | 6.7e-05 |
| bf16 | 1.5 | 32 | 0.547 | 0.0164 | -0.76 | -0.87 (0.52) | 16 | 0.92 | 0.25 | 1.28 / 0.038 | 2.4e-05 |
| bf16 | 1.5 | 64 | 0.137 | 0.00411 | -0.97 | -1.00 (0.00) | 15 | 1.12 | 0.27 | 1.28 / 0.038 | 5.9e-06 |
| bf16 | 1.8 | 16 | 0.722 | 0.0217 | -0.45 | -0.18 (0.91) | 15 | 2.12 | 0.96 | 1.28 / 0.038 | 0.00014 |
| bf16 | 1.8 | 32 | 0.182 | 0.00547 | -0.79 | -0.31 (1.08) | 6 | 2.07 | 1.06 | 1.28 / 0.038 | -0.0026 |
| bf16 | 1.8 | 64 | 0.0457 | 0.00137 | -0.61 | -2.51 (0.00) | 1 | 2.45 | 0.82 | 1.28 / 0.038 | -0.00028 |
| bf16 | 1.9 | 16 | 0.342 | 0.0103 | -0.69 | +0.06 (1.34) | 10 | 2.92 | 1.73 | 1.28 / 0.038 | 0.044 |
| bf16 | 1.9 | 32 | 0.0863 | 0.00259 | -0.91 | -1.22 (0.35) | 2 | 3.75 | 1.18 | 1.28 / 0.038 | 0.025 |
| bf16 | 1.9 | 64 | 0.0216 | 0.000649 | -1.07 | - | 0 | 45.52 | 0.91 | 1.28 / 0.038 | 0.012 |
| bf16 | 1.99 | 16 | 0.0326 | 0.000979 | -0.87 | - | 0 | 11.85 | 5.62 | 1.28 / 0.038 | 0.11 |
| bf16 | 1.99 | 32 | 0.00824 | 0.000247 | -0.87 | - | 0 | 10.63 | 4.72 | 1.28 / 0.038 | 1.2 |
| bf16 | 1.99 | 64 | 0.00206 | 6.19e-05 | -1.01 | - | 0 | 27.50 | 4.05 | 1.28 / 0.038 | 2.5e+05 |

* fp16 omega 1.5: g_st unshifted 0.52 ... 1.03; g shifted 1.45 ... 3.67; finite replicas unshifted 16 ... 16
* fp16 omega 1.8: g_st unshifted 1.12 ... 1.27; g shifted 2.16 ... 2.76; finite replicas unshifted 16 ... 16
* fp16 omega 1.9: g_st unshifted 2.72 ... 3.14; g shifted 3.67 ... 4.27; finite replicas unshifted 16 ... 16
* fp16 omega 1.99: g_st unshifted 9.33 ... 11.44; g shifted 9.31 ... 14.62; finite replicas unshifted 0 ... 5
* bf16 omega 1.5: g_st unshifted 0.20 ... 0.27; g shifted 0.92 ... 1.65; finite replicas unshifted 15 ... 16
* bf16 omega 1.8: g_st unshifted 0.82 ... 1.06; g shifted 2.07 ... 2.45; finite replicas unshifted 1 ... 15
* bf16 omega 1.9: g_st unshifted 0.91 ... 1.73; g shifted 2.92 ... 45.52; finite replicas unshifted 0 ... 10
* bf16 omega 1.99: g_st unshifted 4.05 ... 5.62; g shifted 10.63 ... 27.50; finite replicas unshifted 0 ... 0

## Branches outside the stagnation crossover

* 16-bit configurations of Fig. 1 (second_var): 149 configurations; beta > 0.02 and > 3 s.e.: 9 (omega 1.322 ... 1.994, max beta +2.07); beta < -1 - 3 s.e.: 4 (omega 1.950 ... 1.990, min beta -2.054)
  * shear: over 6, growth 4
  * tgv: over 3, growth 0
* S60: 60 configurations; beta > 0.02 and > 3 s.e.: 1 (omega 1.322 ... 1.322, max beta +0.02); beta < -1 - 3 s.e.: 0
  * shear: over 1, growth 0
  * tgv: over 0, growth 0
* TGV fp16: 50 rows; regular 33, over 8, growth 9; irregular at sigma 0.005 ... 0.116; regular sigma down to 0.010
* TGV bf16: 62 rows; regular 31, over 0, growth 31; irregular at sigma 0.005 ... 0.395; regular sigma down to 0.015
* TRT block decouple: 144 rows, beta < -1 - 3 s.e.: 15 (min -1.134)
* shear S60+EXT, full: 97 rows, over 1, growth 0
* shear S60+EXT, linear: 97 rows, over 0, growth 4

## Rounding modes (results/rz_scan.json, beta_1 from the first passage through e^-1)

* RZ: 78 runs, beta_1 > 0 in 78; c = beta_1 chi = 9.88 ... 13.96
* SR: chi >= 0.03: 56 runs, max |beta_1| 0.121, beyond 3 s.e. 2; chi < 0.03: 14 runs (omega [1.8, 1.9, 1.95, 1.99]), beta_1 +0.00 ... +4.82
  * SR replica s.d. of beta_1 (16 replicas: 4 s.e.) for chi >= 0.03: median 0.014
* RNE: chi >= 0.03: 56 runs, max |beta_1| 5.906, beyond 3 s.e. 50; chi < 0.03: 14 runs (omega [1.8, 1.9, 1.95, 1.99]), beta_1 -0.67 ... +32.17

## Amplitude scan (results/u_scan.md), overlap 2.56 <= U/eps_u <= 20.5

* fp16: 7 amplitudes, sd ln X0 = 0.185, OLS slope d ln X0 / d ln U = +0.074; sd over all 11 amplitudes 0.414
* bf16: 7 amplitudes, sd ln X0 = 0.235, OLS slope d ln X0 / d ln U = -0.129; sd over all 9 amplitudes 0.232

## TGV against the shear law (q = 1/2, U = 1e-2)

* fp16: 33 regular TGV rows, mean beta - shear law = +0.221 (95 % +0.110 ... +0.333); X <= 1.41: 10 rows, regular 4 with sigma 0.22 ... 0.99 and beta -0.27 ... -0.16; excluded rows sigma up to 0.12
  * regular rows whose [1, 2] window is lower by more than 0.3: 0 ()
* bf16: 31 regular TGV rows, mean beta - shear law = +0.300 (95 % +0.190 ... +0.411); X <= 1.41: 26 rows, regular 5 with sigma 0.48 ... 0.99 and beta -0.46 ... -0.27; excluded rows sigma up to 0.40
  * regular rows whose [1, 2] window is lower by more than 0.3: 6 (N=96 omega=1.525 -0.36/-0.93, N=32 omega=1.781 -0.15/-0.45, N=16 omega=1.940 -0.05/-0.83, N=24 omega=1.855 -0.10/-0.52, N=12 omega=1.962 -0.01/-0.88, N=8 omega=1.985 -0.04/-0.75)

## TRT thresholds at fixed omega (bootstrap over the N of each scan)

chi* = x0 of beta = -1/(1 + (chi/x0)^p) over the N scan, rows with beta <= 0.1; 1000 resamples.  Full: block decouple of results/theory_runs.jsonl (chi from the discrete wave number); BGK: block base at sigma = 2 - omega through the same estimator; linear: set TRT of results/lineq_crossover.json (continuum chi; at most 5 % apart at N = 8).  p = 6 is the grid edge (a step).

| equilibrium | prec | omega | sigma_m | rows | chi* | p | 68 % | 95 % |
|---|---|---|---|---|---|---|---|---|
| full | bf16 | 1.5 | 0.02 | 9 | 0.395 | 1.42 | 0.355-0.433 | 0.275-0.494 |
| full | bf16 | 1.5 | 0.1 | 9 | 0.57 | 1.54 | 0.499-0.626 | 0.293-0.692 |
| full | bf16 | 1.5 | 0.5 | 9 | 1.17 | 3.57 | 0.805-1.23 | 0.332-1.66 |
| full | bf16 | 1.5 | 1.0 | 9 | 1.48 | 6.00 | 0.958-1.81 | 0.372-2.47 |
| full | bf16 | 1.9 | 0.02 | 9 | 0.197 | 1.44 | 0.102-0.23 | 0.0366-0.261 |
| full | bf16 | 1.9 | 0.1 | 9 | 0.296 | 0.83 | 0.165-0.435 | 0.0336-0.978 |
| full | bf16 | 1.9 | 0.5 | 9 | 0.59 | 1.17 | 0.404-0.978 | 0.203-1.73 |
| full | bf16 | 1.9 | 1.0 | 9 | 0.63 | 2.38 | 0.5-0.701 | 0.175-0.978 |
| linear | bf16 | 1.5 | 0.1 | 13 | 1.58 | 6.00 | 1.55-1.62 | 1.48-1.68 |
| linear | bf16 | 1.5 | 0.5 | 13 | 2.01 | 6.00 | 1.9-2.25 | 1.78-2.33 |
| linear | bf16 | 1.5 | 1.0 | 13 | 1.89 | 6.00 | 1.75-2.12 | 1.52-2.32 |
| full | fp16 | 1.5 | 0.02 | 9 | 0.333 | 1.74 | 0.317-0.396 | 0.305-0.639 |
| full | fp16 | 1.5 | 0.1 | 9 | 0.384 | 1.81 | 0.355-0.451 | 0.327-0.785 |
| full | fp16 | 1.5 | 0.5 | 9 | 0.6 | 2.23 | 0.503-0.654 | 0.408-0.865 |
| full | fp16 | 1.5 | 1.0 | 9 | 0.825 | 2.37 | 0.671-0.903 | 0.471-1.07 |
| full | fp16 | 1.9 | 0.02 | 6 | 0.169 | 2.04 | 0.163-0.443 | 0.156-0.443 |
| full | fp16 | 1.9 | 0.1 | 7 | 0.015 | 0.43 | 0.015-0.386 | 0.015-0.527 |
| full | fp16 | 1.9 | 0.5 | 6 | 0.621 | 6.00 | 0.551-0.838 | 0.541-1.04 |
| full | fp16 | 1.9 | 1.0 | 9 | 0.189 | 0.60 | 0.0751-0.646 | 0.0343-0.739 |
| linear | fp16 | 1.5 | 0.1 | 14 | 1.67 | 6.00 | 1.61-1.71 | 1.56-1.8 |
| linear | fp16 | 1.5 | 0.5 | 14 | 2.3 | 6.00 | 2.17-2.45 | 2.04-2.76 |
| linear | fp16 | 1.5 | 1.0 | 14 | 2.1 | 6.00 | 1.94-2.29 | 1.7-2.59 |

Endpoint ratio and slope of ln chi* on ln sigma_m per series (bootstrap pairs the resample index):

* full bf16 omega 1.5, sigma_m 0.02 ... 1.0: chi*(1.0)/chi*(0.02) = 3.76 (95 % 1.00-6.33); slope +0.35 (95 % +0.03 ... +0.49); over 0.1 ... 1 slope +0.42 (95 % +0.02 ... +0.69)
* full bf16 omega 1.9, sigma_m 0.02 ... 1.0: chi*(1.0)/chi*(0.02) = 3.19 (95 % 0.94-16.21); slope +0.32 (95 % +0.06 ... +0.83); over 0.1 ... 1 slope +0.35 (95 % -0.24 ... +1.36)
* full fp16 omega 1.5, sigma_m 0.02 ... 1.0: chi*(1.0)/chi*(0.02) = 2.47 (95 % 1.51-2.79); slope +0.23 (95 % +0.08 ... +0.27); over 0.1 ... 1 slope +0.32 (95 % +0.07 ... +0.37)
* full fp16 omega 1.9, sigma_m 0.02 ... 1.0: chi*(1.0)/chi*(0.02) = 1.12 (95 % 0.08-4.40); slope +0.32 (95 % -0.24 ... +0.56); over 0.1 ... 1 slope +1.31 (95 % -0.48 ... +1.80)
* linear bf16 omega 1.5, sigma_m 0.1 ... 1.0: chi*(1.0)/chi*(0.1) = 1.20 (95 % 0.94-1.45); slope +0.09 (95 % -0.01 ... +0.17)
* linear fp16 omega 1.5, sigma_m 0.1 ... 1.0: chi*(1.0)/chi*(0.1) = 1.26 (95 % 1.02-1.59); slope +0.12 (95 % +0.03 ... +0.22)

## Crossover fits with a bootstrap over design points

Eq. (4), x = chi / nu^q; q on the grid -2.5 ... 2.5 (LR = 95 % likelihood-ratio interval, nominal), and 1000 resamples of the design points (16-84 % and 2.5-97.5 %).  X0 = chi*/sqrt(nu) at q = 1/2.  'X0 95 % with U' widens the bootstrap interval by the U-to-U scatter of ln X0 in quadrature.  'full vs linear': the same design points and seeds with both equilibria, resampled together.  TGV: regular rows of results/tgv_crossover.json, with the plateau form beta = -b_inf/(1 + (X/X0)^p).

| set | prec | n rows | design points | q (LR) | q boot 68 % | q boot 95 % | X0 | X0 boot 95 % | X0 95 % with U | p | rms q / 1/2 | rows beta > 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shear S60, full | fp16 | 24 | 24 | 0.45 [0.35, 0.60] | 0.25-0.70 | 0.20-1.30 | 3.53 | 2.5-4.67 | 2.19-5.7 | 2.66 | 0.101 / 0.102 | 7 |
| shear S60, full | bf16 | 12 | 12 | 0.65 [0.55, 0.80] | 0.55-0.70 | 0.35-1.70 | 5.15 | 4.32-5.72 | 3.17-8.35 | 3.30 | 0.096 / 0.113 | 0 |
| shear S60 all U, full | fp16 | 48 | 24 | 0.45 [0.35, 0.50] | 0.30-0.70 | 0.25-1.25 | 3.27 | 2.58-4.61 | 2.05-5.24 | 2.61 | 0.077 / 0.078 | 8 |
| shear S60+EXT, full vs linear | fp16 | 47 | 47 | 0.45 [0.40, 0.55] | 0.30-0.70 | 0.25-1.15 | 3.51 | 2.58-4.64 | 2.18-5.66 | 2.64 | 0.076 / 0.077 | 21 |
| shear S60+EXT, full vs linear | bf16 | 26 | 26 | 0.45 [0.35, 0.50] | 0.35-0.50 | 0.25-0.60 | 4.53 | 3.74-5.13 | 2.78-7.37 | 3.29 | 0.107 / 0.109 | 4 |
| TGV regular | fp16 | 33 | 33 | 0.60 [0.55, 0.70] | 0.55-0.70 | 0.50-0.80 | 0.442 | 0.373-0.707 | 0.335-0.584 | 1.20 | 0.020 / 0.022 | 7 |
| TGV regular | bf16 | 31 | 31 | 0.55 [0.45, 0.70] | 0.45-0.65 | 0.40-0.75 | 0.323 | 0.288-0.492 | 0.251-0.417 | 0.91 | 0.025 / 0.025 | 1 |

* linear, fp16 (47 design points): q = 0.25 (68 % 0.25-0.30, 95 % 0.20-0.40), X0 = 12.4 (95 % 9.73-14.8), p 4.10, rms 0.131, beta > 0 rows 13; paired q_full - q_linear = +0.20 (95 % -0.05 ... +0.90; fraction > 0 0.835); X0 linear / full at q = 1/2 = 3.53 (95 % 2.46-5.10)
* linear, bf16 (26 design points): q = 0.20 (68 % 0.20-0.25, 95 % 0.10-0.30), X0 = 9.93 (95 % 8.07-12.2), p 4.11, rms 0.085, beta > 0 rows 2; paired q_full - q_linear = +0.25 (95 % +0.00 ... +0.40; fraction > 0 0.973); X0 linear / full at q = 1/2 = 2.19 (95 % 1.74-2.90)
* TGV fp16: plateau b_inf 0.33 (68 % 0.27-0.45, 95 % 0.20-1.18; grid 0.2 ... 1.2), X0 1.92 (95 % 0.393-3.15), p 1.83, rms 0.020 against 0.022 with b_inf = 1
* TGV bf16: plateau b_inf 0.50 (68 % 0.44-0.55, 95 % 0.40-0.69; grid 0.2 ... 1.2), X0 1.36 (95 % 0.691-2.16), p 1.38, rms 0.020 against 0.025 with b_inf = 1
* shear S60 at U = 1e-2: X0 bf16 / fp16 = 1.46

## Derived from the FTCS bracket

* fp16: LBM threshold chi* = 3.53 sqrt(nu) meets the bracket 0.30 ... 0.95 at nu = 0.0072 ... 0.0723
* bf16: LBM threshold chi* = 5.15 sqrt(nu) meets the bracket 0.30 ... 0.95 at nu = 0.0034 ... 0.0340

