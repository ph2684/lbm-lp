# v13c B: what the walk corrupts — error energy of u_SR − u_companion at 1 decay time

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


Fractions of E_tot (node mean |delta u|^2); E_ph + E_amp is the tracked-mode error, E_k0 the mean flow, E_rest everything else; E/E_sig relative to the companion's mode energy; Y = theta N_y / (2 pi).

| blk | flow | chi | N_x | N_y | coll | Y_rms (spacings) | E_ph/E | E_amp/E | E_k0/E | E_rest/E | E/E_sig |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | shear | 0.01 | 94 | 94 | proj/bgk | 0.462 | 0.74 | 0.00388 | 0.0116 | 0.244 | 0.00129 |
| A | shear | 0.01 | 94 | 94 | std/bgk | 2.05 | 0.496 | 0.0163 | 0.0363 | 0.452 | 0.037 |
| A | shear | 0.01 | 1 | 66 | proj/bgk | 5.45 | 0.986 | 0.00331 | 0.00704 | 0.00398 | 0.262 |
| C | shear | 0.01 | 1 | 66 | proj/bgk | 5.45 | 0.986 | 0.00331 | 0.00704 | 0.00398 | 0.262 |
| C | shear | 0.01 | 1 | 66 | proj/bgk | 4.53 | 0.976 | 0.00535 | 0.013 | 0.00552 | 0.183 |
| E | shear | 0.01 | 1 | 66 | proj/bgk | 4.72 | 0.979 | 0.00318 | 0.0127 | 0.00543 | 0.198 |
| G | shear | 0.01 | 1 | 66 | proj/bgk | 5.44 | 0.986 | 0.00331 | 0.00704 | 0.00398 | 0.262 |
| A | shear | 0.01 | 1 | 66 | std/bgk | 25.5 | 0.876 | 0.0296 | 0.0697 | 0.0243 | 2.04 |
| C | shear | 0.01 | 1 | 66 | std/bgk | 25.5 | 0.876 | 0.0296 | 0.0697 | 0.0243 | 2.04 |
| C | shear | 0.01 | 1 | 66 | std/bgk | 27.9 | 0.89 | 0.0352 | 0.0555 | 0.0197 | 2.28 |
| E | shear | 0.01 | 1 | 66 | std/bgk | 20.5 | 0.848 | 0.0469 | 0.0798 | 0.0257 | 2.08 |
| G | shear | 0.01 | 1 | 66 | std/bgk | 25.4 | 0.876 | 0.0296 | 0.0697 | 0.0243 | 2.04 |
| G | shear | 0.01 | 1 | 66 | std/l4 | 6.98 | 0.981 | 0.00151 | 0.00534 | 0.0125 | 0.407 |
| A | shear | 0.01 | 4 | 66 | proj/bgk | 2.8 | 0.978 | 0.00253 | 0.00515 | 0.0141 | 0.0718 |
| A | shear | 0.01 | 4 | 66 | std/bgk | 12.2 | 0.889 | 0.0139 | 0.0371 | 0.0601 | 1.12 |
| A | shear | 0.01 | 16 | 66 | proj/bgk | 1.48 | 0.966 | 0.00211 | 0.00681 | 0.0248 | 0.0203 |
| A | shear | 0.01 | 16 | 66 | std/bgk | 5.57 | 0.862 | 0.0195 | 0.0262 | 0.0925 | 0.304 |
| G | shear | 0.01 | 16 | 66 | std/bgk | 5.55 | 0.862 | 0.0195 | 0.0262 | 0.0925 | 0.304 |
| A | shear | 0.01 | 66 | 66 | proj/bgk | 0.616 | 0.84 | 0.00215 | 0.00419 | 0.153 | 0.00409 |
| A | shear | 0.01 | 66 | 66 | std/bgk | 3.59 | 0.722 | 0.0111 | 0.0144 | 0.253 | 0.156 |
| A | shear | 0.03 | 1 | 38 | proj/bgk | 1.35 | 0.951 | 0.0106 | 0.0247 | 0.0134 | 0.0505 |
| C | shear | 0.03 | 1 | 38 | proj/bgk | 1.29 | 0.955 | 0.0081 | 0.0226 | 0.0142 | 0.0474 |
| C | shear | 0.03 | 1 | 38 | proj/bgk | 1.35 | 0.951 | 0.0106 | 0.0247 | 0.0134 | 0.0505 |
| E | shear | 0.03 | 1 | 38 | proj/bgk | 1.35 | 0.961 | 0.00865 | 0.0188 | 0.0114 | 0.0513 |
| G | shear | 0.03 | 1 | 38 | proj/bgk | 1.35 | 0.951 | 0.0106 | 0.0247 | 0.0134 | 0.0505 |
| A | shear | 0.03 | 1 | 38 | std/bgk | 6.19 | 0.853 | 0.0455 | 0.0762 | 0.0255 | 0.902 |
| C | shear | 0.03 | 1 | 38 | std/bgk | 6.87 | 0.824 | 0.0466 | 0.104 | 0.0257 | 1.27 |
| C | shear | 0.03 | 1 | 38 | std/bgk | 6.19 | 0.853 | 0.0455 | 0.0762 | 0.0255 | 0.902 |
| E | shear | 0.03 | 1 | 38 | std/bgk | 6.29 | 0.83 | 0.0464 | 0.0977 | 0.0256 | 0.999 |
| F | shear | 0.03 | 1 | 38 | std/bgk | 19.1 | 0.897 | 0.0165 | 0.0527 | 0.0339 | 2.31 |
| F | shear | 0.03 | 1 | 38 | std/bgk | 79.4 | 0.597 | 0.0134 | 0.152 | 0.238 | 3.46 |
| G | shear | 0.03 | 1 | 38 | std/bgk | 6.17 | 0.853 | 0.0455 | 0.0762 | 0.0255 | 0.902 |
| G | shear | 0.03 | 1 | 38 | std/l4 | 1.79 | 0.94 | 0.00677 | 0.0123 | 0.0409 | 0.0921 |
| A | shear | 0.03 | 4 | 38 | proj/bgk | 0.627 | 0.907 | 0.00967 | 0.0225 | 0.0605 | 0.0118 |
| A | shear | 0.03 | 4 | 38 | std/bgk | 3.59 | 0.789 | 0.0393 | 0.0526 | 0.119 | 0.405 |
| A | shear | 0.03 | 16 | 38 | proj/bgk | 0.278 | 0.802 | 0.00938 | 0.027 | 0.161 | 0.00263 |
| A | shear | 0.03 | 16 | 38 | std/bgk | 1.53 | 0.755 | 0.0308 | 0.0735 | 0.141 | 0.0843 |
| G | shear | 0.03 | 16 | 38 | std/bgk | 1.52 | 0.755 | 0.0308 | 0.0735 | 0.141 | 0.0843 |
| A | shear | 0.03 | 38 | 38 | proj/bgk | 0.203 | 0.661 | 0.00471 | 0.0167 | 0.317 | 0.00171 |
| A | shear | 0.03 | 38 | 38 | std/bgk | 1.04 | 0.516 | 0.0212 | 0.0277 | 0.435 | 0.0566 |
| A | shear | 0.1 | 1 | 13 | proj/bgk | 0.431 | 0.954 | 0.00796 | 0.0199 | 0.018 | 0.0451 |
| C | shear | 0.1 | 1 | 13 | proj/bgk | 0.431 | 0.954 | 0.00796 | 0.0199 | 0.018 | 0.0451 |
| C | shear | 0.1 | 1 | 13 | proj/bgk | 0.432 | 0.954 | 0.00854 | 0.0208 | 0.0169 | 0.044 |
| E | shear | 0.1 | 1 | 13 | proj/bgk | 0.421 | 0.948 | 0.0125 | 0.0205 | 0.0185 | 0.0429 |
| G | shear | 0.1 | 1 | 13 | proj/bgk | 0.437 | 0.954 | 0.00796 | 0.0199 | 0.018 | 0.0451 |
| A | shear | 0.1 | 1 | 13 | std/bgk | 1.48 | 0.77 | 0.074 | 0.123 | 0.0329 | 0.522 |
| C | shear | 0.1 | 1 | 13 | std/bgk | 1.48 | 0.77 | 0.074 | 0.123 | 0.0329 | 0.522 |
| C | shear | 0.1 | 1 | 13 | std/bgk | 1.87 | 0.749 | 0.0419 | 0.189 | 0.0202 | 0.898 |
| E | shear | 0.1 | 1 | 13 | std/bgk | 1.62 | 0.821 | 0.0519 | 0.104 | 0.0236 | 0.673 |
| G | shear | 0.1 | 1 | 13 | std/bgk | 1.49 | 0.77 | 0.074 | 0.123 | 0.0329 | 0.522 |
| G | shear | 0.1 | 1 | 13 | std/l4 | 2.03 | 0.983 | 0.00297 | 0.00617 | 0.00826 | 0.774 |
| A | shear | 0.1 | 4 | 13 | proj/bgk | 0.229 | 0.893 | 0.00663 | 0.0206 | 0.0797 | 0.0136 |
| A | shear | 0.1 | 4 | 13 | std/bgk | 0.87 | 0.746 | 0.042 | 0.0855 | 0.127 | 0.223 |
| A | shear | 0.1 | 13 | 13 | proj/bgk | 0.128 | 0.59 | 0.00883 | 0.0142 | 0.387 | 0.00646 |
| A | shear | 0.1 | 13 | 13 | std/bgk | 0.475 | 0.451 | 0.0428 | 0.0429 | 0.463 | 0.111 |
| A | shear | 0.1 | 16 | 13 | proj/bgk | 10.5 | 0.0079 | 0.00315 | 3.60e-05 | 0.989 | 135 |
| A | shear | 0.1 | 16 | 13 | std/bgk | 19.7 | 0.00403 | 0.00441 | 0.00223 | 0.989 | 127 |
| G | shear | 0.1 | 16 | 13 | std/bgk | 19.9 | 0.00403 | 0.00441 | 0.00223 | 0.989 | 127 |
| F | tgv | 0.03 | 38 | 38 | proj/bgk | 15.2 | 0.0472 | 0.17 | 1.35e-05 | 0.783 | 4.55 |
| F | tgv | 0.03 | 38 | 38 | std/bgk | 24.8 | 0.0251 | 0.155 | 9.26e-04 | 0.819 | 5.54 |
| F | tgv | 0.1 | 21 | 21 | proj/bgk | 0.203 | 0.0577 | 0.0122 | 5.64e-04 | 0.929 | 0.102 |
| F | tgv | 0.1 | 21 | 21 | std/bgk | 1.58 | 0.106 | 0.0945 | 0.00221 | 0.797 | 2.18 |
