# TRT "at Lambda = 1/4": the odd rate and Lambda as run (old form) and in the well-conditioned form

Old form (rates "l4", v11-v14): the kernels store sigma = fl(2 - omega) for the even part and sigma_m = fl(omega)
(= fl(2 - omega_-) for omega_- = 2 - omega) for the odd part and relax the odd part as fl(fl(sigma_m g) - g), i.e.
with the effective rate omega_-_eff = 2 - fl(omega).  fl(omega) lies in [1, 2), where the spacing of the format is
2^-10 (FP16) or 2^-7 (BF16), so the small omega_- is resolved only to that spacing.  The fp64 companions and the
FP32-arithmetic control use the same constants.
New form (rates "l4w"): the odd part is fl(g - fl(som g)) with som = fl(omega_-) = fl(2 - omega) = sigma, so
omega_-_eff = sigma = 2 - omega_eff and Lambda is 1/4 exactly for the effective omega.
Lambda = (1/omega_eff - 1/2)(1/omega_-_eff - 1/2), omega_eff = 2 - sigma.

| format | omega | 2 − omega (nominal omega_-) | old: fl(omega) | old: omega_- | old: error of omega_- | old: Lambda | new: omega_- | new: error | new: Lambda | used in |
|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0.600000 | 1.400000 | 0.601562 | 1.398438 | -0.1 % | 0.25 | 1.398438 | -0.11 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| BF16 | 1.500000 | 0.500000 | 1.500000 | 0.500000 | +0.0 % | 0.25 | 0.500000 | +0.00 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| BF16 | 1.700000 | 0.300000 | 1.703125 | 0.296875 | -1.0 % | 0.2539 | 0.300781 | +0.26 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| BF16 | 1.898558 | 0.101442 | 1.898438 | 0.101562 | +0.1 % | 0.25 | 0.101562 | +0.12 % | 0.2500 | control, RtN store |
| BF16 | 1.900000 | 0.100000 | 1.898438 | 0.101562 | +1.6 % | 0.2462 | 0.100098 | +0.10 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| BF16 | 1.901258 | 0.098742 | 1.898438 | 0.101562 | +2.9 % | 0.2424 | 0.098633 | -0.11 % | 0.2500 | control, RtN store |
| BF16 | 1.902095 | 0.097905 | 1.898438 | 0.101562 | +3.7 % | 0.2412 | 0.098145 | +0.25 % | 0.2500 | control, RtN store |
| BF16 | 1.949583 | 0.050417 | 1.953125 | 0.046875 | -7.0 % | 0.27 | 0.050537 | +0.24 % | 0.2500 | v13 N x N |
| BF16 | 1.949853 | 0.050147 | 1.953125 | 0.046875 | -6.5 % | 0.2674 | 0.050049 | -0.20 % | 0.2500 | control, RtN store; control, SR store; control, mean flow; v13 N x N |
| BF16 | 1.950000 | 0.050000 | 1.953125 | 0.046875 | -6.3 % | 0.2674 | 0.050049 | +0.10 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| BF16 | 1.979691 | 0.020309 | 1.976562 | 0.023438 | +15.4 % | 0.2158 | 0.020264 | -0.22 % | 0.2500 | control, RtN store; control, SR store; v13 N x N |
| BF16 | 1.980000 | 0.020000 | 1.976562 | 0.023438 | +17.2 % | 0.2132 | 0.020020 | +0.10 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| BF16 | 1.998000 | 0.002000 | 2.000000 | 0.000000 | -100.0 % | inf | 0.001999 | -0.05 % | 0.2500 | probes at 2 - omega <= 2e-3 |
| BF16 | 1.999800 | 0.000200 | 2.000000 | 0.000000 | -100.0 % | inf | 0.000200 | +0.14 % | 0.2500 | probes at 2 - omega <= 2e-3 |
| FP16 | 0.600000 | 1.400000 | 0.600098 | 1.399902 | -0.0 % | 0.2503 | 1.400391 | +0.03 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| FP16 | 1.500000 | 0.500000 | 1.500000 | 0.500000 | +0.0 % | 0.25 | 0.500000 | +0.00 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| FP16 | 1.700000 | 0.300000 | 1.700195 | 0.299805 | -0.1 % | 0.2502 | 0.300049 | +0.02 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| FP16 | 1.898518 | 0.101482 | 1.898438 | 0.101562 | +0.1 % | 0.2498 | 0.101501 | +0.02 % | 0.2500 | control, RtN store |
| FP16 | 1.899698 | 0.100302 | 1.899414 | 0.100586 | +0.3 % | 0.2492 | 0.100281 | -0.02 % | 0.2500 | control, RtN store |
| FP16 | 1.900000 | 0.100000 | 1.900391 | 0.099609 | -0.4 % | 0.251 | 0.099976 | -0.02 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| FP16 | 1.900486 | 0.099514 | 1.900391 | 0.099609 | +0.1 % | 0.2497 | 0.099487 | -0.03 % | 0.2500 | control, RtN store |
| FP16 | 1.949583 | 0.050417 | 1.949219 | 0.050781 | +0.7 % | 0.2482 | 0.050415 | -0.00 % | 0.2500 | v13 N x N |
| FP16 | 1.949853 | 0.050147 | 1.950195 | 0.049805 | -0.7 % | 0.2517 | 0.050140 | -0.01 % | 0.2500 | control, RtN store |
| FP16 | 1.950000 | 0.050000 | 1.950195 | 0.049805 | -0.4 % | 0.2509 | 0.049988 | -0.02 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| FP16 | 1.980000 | 0.020000 | 1.980469 | 0.019531 | -2.3 % | 0.2561 | 0.020004 | +0.02 % | 0.2500 | v13 momentum per step; v13 single-step kappa, 1 x N_y |
| FP16 | 1.998000 | 0.002000 | 1.998047 | 0.001953 | -2.3 % | 0.2561 | 0.002001 | +0.04 % | 0.2500 | probes at 2 - omega <= 2e-3 |
| FP16 | 1.999800 | 0.000200 | 2.000000 | 0.000000 | -100.0 % | inf | 0.000200 | +0.02 % | 0.2500 | probes at 2 - omega <= 2e-3 |
| FP32 | 0.600000 | 1.400000 | 0.600000 | 1.400000 | -0.0 % | 0.25 | 1.400000 | -0.00 % | 0.2500 | v13 single-step kappa, 1 x N_y |
| FP32 | 1.500000 | 0.500000 | 1.500000 | 0.500000 | +0.0 % | 0.25 | 0.500000 | +0.00 % | 0.2500 | v13 single-step kappa, 1 x N_y |
| FP32 | 1.700000 | 0.300000 | 1.700000 | 0.300000 | -0.0 % | 0.25 | 0.300000 | +0.00 % | 0.2500 | v13 single-step kappa, 1 x N_y |
| FP32 | 1.900000 | 0.100000 | 1.900000 | 0.100000 | +0.0 % | 0.25 | 0.100000 | +0.00 % | 0.2500 | v13 single-step kappa, 1 x N_y |
| FP32 | 1.950000 | 0.050000 | 1.950000 | 0.050000 | -0.0 % | 0.25 | 0.050000 | +0.00 % | 0.2500 | v13 single-step kappa, 1 x N_y |
| FP32 | 1.980000 | 0.020000 | 1.980000 | 0.020000 | -0.0 % | 0.25 | 0.020000 | -0.00 % | 0.2500 | v13 single-step kappa, 1 x N_y |
