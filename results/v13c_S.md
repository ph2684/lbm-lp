# v13c S: is the exponential error growth a seeded flow instability?  (post hoc)

E_tot (node mean |delta u|^2, mean over replicas) relative to the companion's mode energy E_sig, for three pairs from the same state: run = SR from the dithered state vs fp64 from it (blocks F, G); seed = fp64 from the dithered state vs fp64 from the exact state (no round-off after t = 0); exact = SR from the exact state vs fp64 from it (round-off after t = 0 only).

| flow | chi | N_x x N_y | coll | pair | E/E_sig at 0.1 | E/E_sig at 0.25 | E/E_sig at 0.5 | E/E_sig at 1.0 |
|---|---|---|---|---|---|---|---|---|
| shear | 0.01 | 16 x 66 | std | run | 0.00857 | 0.0182 | 0.0591 | 0.304 |
| shear | 0.01 | 16 x 66 | std | seed | 5.59e-08 | 2.60e-07 | 9.94e-07 | 3.93e-06 |
| shear | 0.01 | 16 x 66 | std | exact | 0.00781 | 0.0168 | 0.0619 | 0.384 |
| shear | 0.03 | 16 x 38 | std | run | 0.00605 | 0.00871 | 0.0195 | 0.0843 |
| shear | 0.03 | 16 x 38 | std | seed | 4.76e-08 | 1.37e-07 | 4.84e-07 | 1.88e-06 |
| shear | 0.03 | 16 x 38 | std | exact | 0.00573 | 0.00902 | 0.0222 | 0.101 |
| shear | 0.1 | 16 x 13 | std | run | 0.0105 | 0.421 | 1.98 | 127 |
| shear | 0.1 | 16 x 13 | std | seed | 7.49e-07 | 9.09e-05 | 0.103 | 2.22 |
| shear | 0.1 | 16 x 13 | std | exact | 0.0098 | 0.399 | 1.75 | 2.48 |
| tgv | 0.03 | 38 x 38 | proj | run | 0.00152 | 0.00774 | 0.206 | 4.55 |
| tgv | 0.03 | 38 x 38 | proj | seed | 6.62e-07 | 5.44e-06 | 3.21e-04 | 0.109 |
| tgv | 0.03 | 38 x 38 | proj | exact | 0.00166 | 0.00915 | 0.253 | 4.68 |
| tgv | 0.03 | 38 x 38 | std | run | 0.0415 | 0.262 | 2.46 | 5.54 |
| tgv | 0.03 | 38 x 38 | std | seed | 6.62e-07 | 5.44e-06 | 3.21e-04 | 0.109 |
| tgv | 0.03 | 38 x 38 | std | exact | 0.0419 | 0.24 | 2.7 | 5.2 |
| tgv | 0.1 | 21 x 21 | proj | run | 0.00115 | 0.00223 | 0.00822 | 0.102 |
| tgv | 0.1 | 21 x 21 | proj | seed | 6.69e-07 | 1.91e-06 | 9.64e-06 | 1.94e-04 |
| tgv | 0.1 | 21 x 21 | proj | exact | 0.00116 | 0.00246 | 0.0101 | 0.142 |
| tgv | 0.1 | 21 x 21 | std | run | 0.0174 | 0.0711 | 0.314 | 2.18 |
| tgv | 0.1 | 21 x 21 | std | seed | 6.69e-07 | 1.91e-06 | 9.64e-06 | 1.94e-04 |
| tgv | 0.1 | 21 x 21 | std | exact | 0.0173 | 0.0702 | 0.303 | 2.27 |
