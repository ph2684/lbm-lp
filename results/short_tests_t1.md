# Short test 1: between-design variation of the exponent q (scripts/amp_order.py t1)

Designs of the WP2 kind (chi lines 0.28-3.2, 1.05 <= omega <= 1.99, horner, 16 replicas, beta over [0.2, 1]): WP2 (seed block AO, quarter-octave N grid) and SD0-SD5 (seed blocks SD<off>, the same grid shifted by off/24 octave; SD0 = the WP2 grid with new seeds).  'Table I' = the 58 fp16 rows of Table I (fp16, r = 20.5 only; no fixed-chi lines, so no crossings).  Crossover fit and crossings exactly as WP2; 95 % from 1000 resamples (design points, lines; crossings: replicas).  Between-design s.d. over the designs of the WP2 kind, 95 % from chi-square (Wilson-Hilferty); 'within' = median bootstrap s.e. (95 % width / 3.92) of one design.


## fp16, r = 20.5 (U = 0.01)

| design | N offset (oct) | rows | configs shared with WP2 | q fit | q design 95 % | q line 95 % | X0 fit | X0 design 95 % | X0 line 95 % | rms q / 1/2 | crossings ok / <min / >max | q cross (rep 95 %) | X0 cross (q = 1/2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Table I | - | 58 | - | 0.50 | 0.40-0.70 | 0.40-0.75 | 2.09 | 1.85-2.33 | 1.87-2.26 | 0.077 / 0.077 | - | - | - |
| WP2 | 0/24 | 113 | 113 | 0.80 | 0.60-1.00 | 0.50-1.10 | 1.77 | 1.52-2.02 | 1.30-2.25 | 0.116 / 0.134 | 5 / 0 / 3 | 0.99 (0.42-1.05) | 1.77 |
| SD0 | 0/24 | 113 | 113 | 0.70 | 0.50-1.00 | 0.50-0.95 | 1.83 | 1.55-2.08 | 1.43-2.24 | 0.123 / 0.132 | 5 / 0 / 3 | 0.42 (0.33-0.44) | 2.13 |
| SD1 | 1/24 | 114 | 25 | 0.70 | 0.60-0.85 | 0.50-0.95 | 1.81 | 1.59-2.04 | 1.41-2.24 | 0.099 / 0.113 | 5 / 0 / 3 | 0.73 (0.28-1.23) | 1.84 |
| SD2 | 2/24 | 114 | 9 | 0.70 | 0.50-0.85 | 0.45-0.85 | 1.81 | 1.56-2.05 | 1.47-2.18 | 0.127 / 0.137 | 5 / 0 / 3 | 0.59 (0.30-0.63) | 1.86 |
| SD3 | 3/24 | 114 | 5 | 0.60 | 0.50-0.75 | 0.45-0.75 | 1.87 | 1.68-2.07 | 1.53-2.18 | 0.094 / 0.100 | 5 / 0 / 3 | 0.83 (0.57-0.88) | 1.77 |
| SD4 | 4/24 | 119 | 16 | 0.65 | 0.50-0.80 | 0.45-0.80 | 1.81 | 1.61-2.04 | 1.49-2.12 | 0.111 / 0.117 | 5 / 0 / 3 | 0.38 (0.35-0.73) | 2.06 |
| SD5 | 5/24 | 113 | 24 | 1.00 | 0.60-1.30 | 0.50-1.35 | 1.56 | 1.19-1.92 | 1.03-2.20 | 0.149 / 0.177 | 5 / 0 / 3 | 0.80 (0.33-0.88) | 1.65 |

Between the designs of the WP2 kind:

| quantity | k | mean | between s.d. (95 %) | min-max | within-design s.e. (median) |
|---|---|---|---|---|---|
| q fit | 7 | 0.736 | 0.131 (0.085-0.293) | 0.60-1.00 | 0.089 |
| ln X0 fit | 7 | 0.573 | 0.060 (0.039-0.133) | 0.44-0.62 | 0.070 |
| q cross | 7 | 0.677 | 0.226 (0.146-0.505) | 0.38-0.99 | 0.096 |
| ln X0 cross | 7 | 0.621 | 0.090 (0.058-0.201) | 0.50-0.76 | nan |
| q fit, with Table I | 8 | | 0.147 (0.098-0.303) | | |

Pooled rows (300 resamples; design points of different designs are distinct, lines are per design; crossings: OLS over every bracketed line of every design):

| rows | n | q fit (profile) | q design 95 % | q line 95 % | X0 fit | X0 design 95 % | X0 line 95 % | q cross (lines ok) | X0 cross |
|---|---|---|---|---|---|---|---|---|---|
| pooled, WP2 kind | 800 | 0.70 [0.70, 0.75] | 0.65-0.80 | 0.60-0.85 | 1.78 | 1.67-1.88 | 1.60-1.97 | 0.52 (35) | 1.86 |
| pooled, WP2 kind, even N | 421 | 0.80 [0.75, 0.85] | 0.70-0.90 | 0.62-0.95 | 1.70 | 1.57-1.85 | 1.46-1.93 | 0.50 (33) | 1.88 |
| pooled, WP2 kind, odd N | 379 | 0.65 [0.60, 0.65] | 0.55-0.70 | 0.55-0.70 | 1.89 | 1.77-2.02 | 1.72-2.07 | 0.68 (34) | 1.88 |
| pooled + Table I | 858 | 0.70 [0.70, 0.70] | 0.65-0.80 | 0.60-0.80 | 1.79 | 1.70-1.89 | 1.64-1.97 | 0.52 (35) | 1.86 |

Seeds only (SD0 against WP2 on the same 113 configurations): d beta mean -0.011, s.d. 0.055, max |d beta| 0.312, 8 with |d beta| > 0.1.

## bf16, r = 20.5 (U = 0.08)

| design | N offset (oct) | rows | configs shared with WP2 | q fit | q design 95 % | q line 95 % | X0 fit | X0 design 95 % | X0 line 95 % | rms q / 1/2 | crossings ok / <min / >max | q cross (rep 95 %) | X0 cross (q = 1/2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WP2 | 0/24 | 76 | 76 | 0.55 | 0.45-0.65 | 0.45-0.65 | 2.62 | 2.41-2.84 | 2.43-2.87 | 0.141 / 0.141 | 6 / 0 / 2 | 0.44 (0.40-0.49) | 2.84 |
| SD0 | 0/24 | 76 | 76 | 0.55 | 0.45-0.65 | 0.45-0.60 | 2.59 | 2.39-2.79 | 2.38-2.85 | 0.131 / 0.133 | 6 / 0 / 2 | 0.43 (0.39-0.49) | 2.88 |
| SD1 | 1/24 | 76 | 31 | 0.45 | 0.40-0.55 | 0.40-0.55 | 2.79 | 2.53-3.06 | 2.57-3.02 | 0.146 / 0.148 | 6 / 0 / 2 | 0.43 (0.42-0.45) | 3.01 |
| SD2 | 2/24 | 76 | 16 | 0.45 | 0.40-0.55 | 0.40-0.50 | 2.78 | 2.59-3.02 | 2.64-2.91 | 0.145 / 0.146 | 6 / 0 / 2 | 0.43 (0.40-0.44) | 2.94 |
| SD3 | 3/24 | 76 | 8 | 0.40 | 0.35-0.50 | 0.30-0.55 | 2.76 | 2.50-3.04 | 2.47-3.06 | 0.136 / 0.147 | 6 / 0 / 2 | 0.40 (0.36-0.41) | 2.80 |
| SD4 | 4/24 | 84 | 24 | 0.50 | 0.45-0.60 | 0.45-0.55 | 2.60 | 2.39-2.83 | 2.47-2.74 | 0.152 / 0.152 | 6 / 0 / 2 | 0.42 (0.41-0.45) | 3.02 |
| SD5 | 5/24 | 78 | 32 | 0.55 | 0.45-0.60 | 0.45-0.60 | 2.58 | 2.33-2.85 | 2.43-2.78 | 0.167 / 0.169 | 6 / 0 / 2 | 0.45 (0.40-0.49) | 2.97 |

Between the designs of the WP2 kind:

| quantity | k | mean | between s.d. (95 %) | min-max | within-design s.e. (median) |
|---|---|---|---|---|---|
| q fit | 7 | 0.493 | 0.061 (0.039-0.136) | 0.40-0.55 | 0.038 |
| ln X0 fit | 7 | 0.984 | 0.036 (0.023-0.080) | 0.95-1.03 | 0.043 |
| q cross | 7 | 0.429 | 0.015 (0.010-0.034) | 0.40-0.45 | 0.014 |
| ln X0 cross | 7 | 1.072 | 0.028 (0.018-0.063) | 1.03-1.10 | nan |

Pooled rows (300 resamples; design points of different designs are distinct, lines are per design; crossings: OLS over every bracketed line of every design):

| rows | n | q fit (profile) | q design 95 % | q line 95 % | X0 fit | X0 design 95 % | X0 line 95 % | q cross (lines ok) | X0 cross |
|---|---|---|---|---|---|---|---|---|---|
| pooled, WP2 kind | 542 | 0.50 [0.50, 0.50] | 0.45-0.50 | 0.45-0.50 | 2.68 | 2.60-2.77 | 2.60-2.76 | 0.43 (42) | 2.92 |
| pooled, WP2 kind, even N | 278 | 0.50 [0.50, 0.50] | 0.45-0.55 | 0.45-0.55 | 2.74 | 2.58-2.88 | 2.59-2.89 | 0.46 (33) | 2.81 |
| pooled, WP2 kind, odd N | 264 | 0.50 [0.50, 0.50] | 0.45-0.50 | 0.45-0.50 | 2.64 | 2.53-2.75 | 2.54-2.74 | 0.45 (24) | 2.66 |

Seeds only (SD0 against WP2 on the same 76 configurations): d beta mean +0.002, s.d. 0.081, max |d beta| 0.241, 15 with |d beta| > 0.1.

## fp16, r = 5.12 (U = 0.0025)

| design | N offset (oct) | rows | configs shared with WP2 | q fit | q design 95 % | q line 95 % | X0 fit | X0 design 95 % | X0 line 95 % | rms q / 1/2 | crossings ok / <min / >max | q cross (rep 95 %) | X0 cross (q = 1/2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WP2 | 0/24 | 113 | 113 | 0.60 | 0.50-0.65 | 0.50-0.65 | 2.07 | 1.91-2.26 | 1.84-2.36 | 0.075 / 0.079 | 5 / 0 / 3 | 0.67 (0.65-0.69) | 1.95 |
| SD0 | 0/24 | 113 | 113 | 0.60 | 0.55-0.65 | 0.50-0.65 | 2.07 | 1.91-2.26 | 1.83-2.36 | 0.072 / 0.078 | 5 / 0 / 3 | 0.67 (0.65-0.68) | 1.96 |
| SD1 | 1/24 | 114 | 25 | 0.60 | 0.55-0.70 | 0.50-0.70 | 2.06 | 1.91-2.25 | 1.82-2.40 | 0.073 / 0.080 | 5 / 0 / 3 | 0.72 (0.69-0.74) | 1.96 |
| SD2 | 2/24 | 114 | 9 | 0.60 | 0.50-0.65 | 0.45-0.70 | 2.04 | 1.89-2.22 | 1.80-2.37 | 0.079 / 0.084 | 5 / 0 / 3 | 0.70 (0.67-0.72) | 1.93 |
| SD3 | 3/24 | 114 | 5 | 0.55 | 0.50-0.60 | 0.45-0.65 | 2.06 | 1.92-2.22 | 1.84-2.30 | 0.077 / 0.078 | 5 / 0 / 3 | 0.65 (0.64-0.67) | 2.02 |
| SD4 | 4/24 | 119 | 16 | 0.55 | 0.50-0.60 | 0.45-0.65 | 2.05 | 1.91-2.21 | 1.84-2.30 | 0.075 / 0.077 | 5 / 0 / 3 | 0.62 (0.61-0.64) | 2.00 |
| SD5 | 5/24 | 113 | 24 | 0.60 | 0.50-0.65 | 0.45-0.70 | 2.05 | 1.89-2.22 | 1.82-2.38 | 0.078 / 0.082 | 5 / 0 / 3 | 0.64 (0.62-0.67) | 1.92 |

Between the designs of the WP2 kind:

| quantity | k | mean | between s.d. (95 %) | min-max | within-design s.e. (median) |
|---|---|---|---|---|---|
| q fit | 7 | 0.586 | 0.024 (0.016-0.054) | 0.55-0.60 | 0.038 |
| ln X0 fit | 7 | 0.722 | 0.006 (0.004-0.013) | 0.71-0.73 | 0.042 |
| q cross | 7 | 0.668 | 0.033 (0.021-0.073) | 0.62-0.72 | 0.009 |
| ln X0 cross | 7 | 0.675 | 0.018 (0.012-0.041) | 0.65-0.71 | nan |

Pooled rows (300 resamples; design points of different designs are distinct, lines are per design; crossings: OLS over every bracketed line of every design):

| rows | n | q fit (profile) | q design 95 % | q line 95 % | X0 fit | X0 design 95 % | X0 line 95 % | q cross (lines ok) | X0 cross |
|---|---|---|---|---|---|---|---|---|---|
| pooled, WP2 kind | 800 | 0.55 [0.55, 0.60] | 0.55-0.60 | 0.55-0.60 | 2.07 | 1.99-2.12 | 1.97-2.17 | 0.66 (35) | 1.96 |
| pooled, WP2 kind, even N | 421 | 0.60 [0.55, 0.60] | 0.55-0.60 | 0.55-0.60 | 2.02 | 1.95-2.11 | 1.94-2.12 | 0.67 (32) | 2.01 |
| pooled, WP2 kind, odd N | 379 | 0.55 [0.55, 0.60] | 0.55-0.60 | 0.55-0.60 | 2.10 | 2.02-2.20 | 1.99-2.24 | 0.68 (35) | 2.08 |

Seeds only (SD0 against WP2 on the same 113 configurations): d beta mean +0.000, s.d. 0.010, max |d beta| 0.048, 0 with |d beta| > 0.1.
