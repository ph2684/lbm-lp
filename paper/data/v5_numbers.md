# Derived numbers of the v5 manuscript (paper/scripts/v5_figures.py)

## Cell Knudsen bounds (formulas of the manuscript, constants from the results above)

* X0 = 4.35 (pooled):
* fp16 L = 16: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.00033; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.0027
* fp16 L = 32: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.0053; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.011
* fp16 L = 64: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.084; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.044
* fp16: the two bounds cross at L = 2 pi sqrt(chi*/(X0^2 eps)) = 46.2
* X0 = 4.35 (pooled):
* bf16 L = 16: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.021; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.022
* bf16 L = 32: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.34; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.088
* bf16 L = 64: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 5.4; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.35
* bf16: the two bounds cross at L = 2 pi sqrt(chi*/(X0^2 eps)) = 16.3
* X0 = 3.27 (per format):
* fp16 L = 16: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.00019; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.0027
* fp16 L = 32: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.003; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.011
* fp16 L = 64: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.048; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.044
* fp16: the two bounds cross at L = 2 pi sqrt(chi*/(X0^2 eps)) = 61.5
* X0 = 5.15 (per format):
* bf16 L = 16: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.029; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.022
* bf16 L = 32: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 0.47; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.088
* bf16 L = 64: decaying LBM stall bound Kn_D = sqrt3 (X0 eps)^2 L^4/(2 pi)^4 = 7.5; single-field chi* = 0.5 bound sqrt3 chi* eps L^2/(2 pi)^2 = 0.35
* bf16: the two bounds cross at L = 2 pi sqrt(chi*/(X0^2 eps)) = 13.8
* channel H = 32, eta = 0.01, c90 = 1.16: Kn_D >= (c/eta) sqrt3 eps H^2 / 8 = 0.0015
* channel H = 32, eta = 0.01, c90 = 0.652: Kn_D >= (c/eta) sqrt3 eps H^2 / 8 = 7.1

## Decaying LBM, RNE (results/second_var.json, one row per configuration)

* configurations: 240; with replicas lost to non-finite amplitudes: 9 (source rows with a loss: 11, replicas lost: 23); configurations with every replica lost: 0
* fp32: 91 configurations, chi 88.7 ... 2.27e+04; chi >= 1: 91 (75 with |beta| > 2 s.e.), median c = |beta| chi = 0.0292, 90th percentile 0.33; beta > 2 s.e.: 32; beta < -1 - 2 s.e.: 0
* fp16: 107 configurations, chi 0.0165 ... 17.5; chi >= 1: 57 (49 with |beta| > 2 s.e.), median c = |beta| chi = 0.0649, 90th percentile 0.262; beta > 2 s.e.: 28; beta < -1 - 2 s.e.: 1
* bf16: 42 configurations, chi 0.00207 ... 2.19; chi >= 1: 3 (3 with |beta| > 2 s.e.), median c = |beta| chi = 0.168, 90th percentile 0.819; beta > 2 s.e.: 0; beta < -1 - 2 s.e.: 3
* all formats, chi >= 1, |beta| > 2 s.e.: 127 rows, median c 0.0533
* slope of ln|beta| on ln chi, hi fp32: -1.598 +- 0.167 (n = 75)
* slope of ln|beta| on ln chi, hi fp16: -1.458 +- 0.234 (n = 49)
* slope of ln|beta| on ln chi, hi pooled: -1.215 +- 0.050 (n = 127)

## FTCS control (results/ftcs_control.json)

* var a, 1-D RNE 16-bit: chi < 0.3: 58 rows, median beta -1.000; 0.7 <= chi < 1: 13 rows, median beta +0.174
* var b, 1-D RNE 16-bit: chi < 0.3: 58 rows, median beta -1.000; 0.7 <= chi < 1: 13 rows, median beta +0.186
* var d, 1-D RNE 16-bit: chi < 0.3: 58 rows, median beta -1.000; 0.7 <= chi < 1: 13 rows, median beta +0.186

## Ghost amplitude (results/theory_runs.jsonl via scripts/theory_runs.load)

* base rows with beta > -0.5 (77): median gP / D_OU = 1.05, 16-84 % range 0.86 ... 1.35; simple slope of ln gP on ln[sigma(2-sigma)] -0.528
* base rows with beta > -0.5 (77): median gQ / D_OU = 1.24, 16-84 % range 1.00 ... 1.49; simple slope of ln gQ on ln[sigma(2-sigma)] -0.601
* partly stalled base rows (-0.8 <= beta <= -0.2, 31): median g / D_OU = 1.34 (g = sqrt(gP^2 + gQ^2)); implied chi* = 1.13 / (1.34) sqrt(24 nu) = 4.14 sqrt(nu)
* base rows with beta < -0.9 (20): median gP / D_OU = 0.366
* linear equilibrium (8 rows): beta -1.0003 ... -0.9899; gP 0.08 ... 0.86
* base grid: N in [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256], sigma in [0.0043, 0.0047, 0.0064, 0.0076, 0.0085, 0.0095, 0.0106, 0.0113, 0.0151, 0.017, 0.0188, 0.02, 0.0211, 0.0225, 0.0253, 0.0281, 0.0299, 0.0336, 0.0373, 0.0419, 0.0446, 0.0464, 0.05, 0.059, 0.0621, 0.0661, 0.0732, 0.082, 0.0872, 0.0907, 0.0976, 0.1, 0.1014, 0.1078, 0.1146, 0.128, 0.1412, 0.1575, 0.1671, 0.1735, 0.1861, 0.1931, 0.2, 0.2046, 0.2168, 0.2273, 0.2407, 0.2639, 0.292, 0.3085, 0.3193, 0.3405, 0.3522, 0.3713, 0.3912, 0.4082, 0.4296, 0.4662, 0.5, 0.5096, 0.5345, 0.5507, 0.5819, 0.5989, 0.6263, 0.6544, 0.6781, 0.7073, 0.7562, 0.8123, 0.8436, 0.8636, 0.9015, 0.9218, 0.9539, 0.9862]

## TRT decoupling (results/theory_decouple.json)

* bf16 omega 1.5 sigma_m 0.02: chi* 0.395, p 1.42, chi* g 0.90
* bf16 omega 1.5 sigma_m 0.1: chi* 0.57, p 1.54, chi* g 1.13
* bf16 omega 1.5 sigma_m 0.5: chi* 1.17, p 3.57, chi* g 1.08
* bf16 omega 1.5 sigma_m 1.0: chi* 1.48, p 6.00, chi* g nan
* bf16 omega 1.9 sigma_m 0.02: chi* 0.197, p 1.44, chi* g 1.01
* bf16 omega 1.9 sigma_m 0.1: chi* 0.296, p 0.83, chi* g 1.10
* bf16 omega 1.9 sigma_m 0.5: chi* 0.59, p 1.17, chi* g 1.02
* bf16 omega 1.9 sigma_m 1.0: chi* 0.63, p 2.38, chi* g 0.79
* fp16 omega 1.5 sigma_m 0.02: chi* 0.333, p 1.74, chi* g 0.81
* fp16 omega 1.5 sigma_m 0.1: chi* 0.384, p 1.81, chi* g 0.79
* fp16 omega 1.5 sigma_m 0.5: chi* 0.6, p 2.23, chi* g 0.61
* fp16 omega 1.5 sigma_m 1.0: chi* 0.825, p 2.37, chi* g 0.60
* fp16 omega 1.9 sigma_m 0.02: chi* 0.169, p 2.04, chi* g 0.94
* fp16 omega 1.9 sigma_m 0.1: chi* 0.015, p 0.43, chi* g 0.05
* fp16 omega 1.9 sigma_m 0.5: chi* 0.621, p 6.00, chi* g 1.06
* fp16 omega 1.9 sigma_m 1.0: chi* 0.189, p 0.60, chi* g 0.22
* bf16 omega 1.5: chi* ratio max/min over sigma_m = 3.76
* bf16 omega 1.9: chi* ratio max/min over sigma_m = 3.19
* fp16 omega 1.5: chi* ratio max/min over sigma_m = 2.47

## Forced flows, RNE, one column (results/ceiling.json)

* rows 1032, non-finite 13 (bf16 poiseuille n=32 om=1.99 U=0.01 exact det, bf16 poiseuille n=64 om=1.99 U=0.01 exact dith, bf16 poiseuille n=128 om=1.99 U=0.01 exact det, bf16 poiseuille n=256 om=1.5 U=0.01 rest dith, fp16 poiseuille n=256 om=1.99 U=0.01 exact dith, bf16 poiseuille n=256 om=1.99 U=0.01 exact det, bf16 poiseuille n=256 om=1.99 U=0.01 exact dith, bf16 kolmogorov n=64 om=1.99 U=0.01 exact dith, fp16 kolmogorov n=128 om=1.99 U=0.01 exact dith, bf16 kolmogorov n=128 om=1.99 U=0.01 exact det, bf16 kolmogorov n=128 om=1.99 U=0.01 exact dith, bf16 kolmogorov n=256 om=1.99 U=0.01 exact dith, fp16 poiseuille n=64 om=1.5 U=0.0868056 exact det)
* unique configurations (det preferred over dithered): 720; with a non-finite run: 11 (from rest: 1)
* rest fp32 kolmogorov: chi >= 1 rows 49, median c 0.338, 90th percentile 0.901, OLS slope -0.93, q > 0 in 16
* rest fp32 poiseuille: chi >= 1 rows 51, median c 0.519, 90th percentile 1.25, OLS slope -1.09, q > 0 in 21
* rest fp32 both: chi >= 1 rows 100, median c 0.478, 90th percentile 1.16, OLS slope -1.03, q > 0 in 37
* rest fp16 kolmogorov: chi >= 1 rows 26, median c 0.349, 90th percentile 0.601, OLS slope -0.50, q > 0 in 1
* rest fp16 poiseuille: chi >= 1 rows 6, median c 0.615, 90th percentile 0.993, OLS slope +1.06, q > 0 in 2
* rest fp16 both: chi >= 1 rows 32, median c 0.352, 90th percentile 0.652, OLS slope -0.40, q > 0 in 3
* rest bf16 both: chi >= 1 rows 4, median c 0.6, 90th percentile 0.703, OLS slope -3.14, q > 0 in 0
* rest all formats: chi >= 1 rows 136, median c 0.448
* rest chi < 0.1: 136 rows, median q -0.995
* exact fp32 kolmogorov: chi >= 1 rows 49, median c 0.104, 90th percentile 0.926, OLS slope -1.07, q > 0 in 24
* exact fp32 poiseuille: chi >= 1 rows 51, median c 0.488, 90th percentile 0.962, OLS slope -1.21, q > 0 in 22
* exact fp32 both: chi >= 1 rows 100, median c 0.247, 90th percentile 0.954, OLS slope -1.18, q > 0 in 46
* exact fp16 kolmogorov: chi >= 1 rows 26, median c 0.141, 90th percentile 0.391, OLS slope -1.51, q > 0 in 4
* exact fp16 poiseuille: chi >= 1 rows 6, median c 0.0219, 90th percentile 0.198, OLS slope -0.89, q > 0 in 3
* exact fp16 both: chi >= 1 rows 32, median c 0.122, 90th percentile 0.379, OLS slope -1.52, q > 0 in 7
* exact bf16 both: chi >= 1 rows 4, median c 0.0593, 90th percentile 0.305, OLS slope -16.45, q > 0 in 4
* exact all formats: chi >= 1 rows 136, median c 0.189
* exact chi < 0.1: 132 rows, median q -0.754

