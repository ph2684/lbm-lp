# Collapse of RNE errors on chi = per-step relative change / eps_u (scripts/collapse.py)

Decaying: chi = lambda / eps_u, err = beta (window [0.2, 1] for stagnation rows, t >= 0.2 steps for replicas).  Forced: chi = (F / U) / eps_u, err = q / q* - 1.  RNE, int36, sigma, shift, all arithmetic in the format.  c = |err| chi.

## Branch chi >= 1: |err| = c / chi

| family | rows | median c | 95 % | c90 | 95 % | max c | slope of log|err| on log chi | s.e. |
|---|---|---|---|---|---|---|---|---|
| decaying, plain | 28 | 0.0225 | [0.00775, 0.0553] | 0.13 | [0.0589, 0.316] | 0.318 | -1.20 | 0.07 |
| decaying, fp32 | 16 | 0.00721 | [0.00464, 0.0374] | 0.205 | [0.0152, 0.318] | 0.318 | -1.36 | 0.25 |
| decaying, fp16 | 11 | 0.0426 | [0.0223, 0.0608] | 0.0646 | [0.0569, 0.213] | 0.213 | -1.04 | 0.34 |
| forced, plain | 390 | 0.329 | [0.27, 0.375] | 0.954 | [0.856, 1.08] | 4.3 | -0.97 | 0.02 |
| forced, fp32 | 272 | 0.43 | [0.291, 0.484] | 1.09 | [0.947, 1.27] | 4.3 | -1.12 | 0.04 |
| forced, fp16 | 105 | 0.249 | [0.161, 0.329] | 0.637 | [0.514, 0.713] | 1.08 | -0.99 | 0.20 |
| forced, bf16 | 13 | 0.246 | [0.1, 0.545] | 0.71 | [0.371, 0.724] | 0.724 | -10.44 | 4.22 |

## Binned in chi (plain rows): median err and median |err| chi

| chi bin | decaying rows | median err | median c | forced rows | median err | median c |
|---|---|---|---|---|---|---|
| [0, 0.01) | 7 | -0.927 | 0.00404 | 162 | -0.996 | 0.00219 |
| [0.01, 0.1) | 20 | -0.837 | 0.0291 | 208 | -0.926 | 0.0339 |
| [0.1, 0.3) | 11 | -0.182 | 0.109 | 134 | -0.679 | 0.121 |
| [0.3, 1) | 10 | -0.472 | 0.198 | 149 | -0.433 | 0.27 |
| [1, 3) | 8 | -0.0245 | 0.0553 | 95 | -0.113 | 0.256 |
| [3, 10) | 3 | +0.00804 | 0.0353 | 24 | -0.0548 | 0.506 |
| [10, 100) | 2 | -0.00128 | 0.0272 | 47 | -0.012 | 0.608 |
| [100, 1000) | 6 | -9.95e-05 | 0.0374 | 86 | -6.53e-05 | 0.431 |
| [1000, 10000) | 7 | +8.8e-07 | 0.00523 | 97 | -2.9e-05 | 0.293 |
| [10000, 100000) | 2 | -4.15e-06 | 0.0479 | 28 | +3.38e-06 | 0.309 |
| [100000, 1e+09) | 0 | - | - | 13 | -9.55e-07 | 0.111 |

## Outliers (plain rows with chi >= 1 and |err| chi > 3, or chi < 1 and err > -0.5)

| src | flow | prec | N | omega | U | chi | err | s.e. | c | note |
|---|---|---|---|---|---|---|---|---|---|---|
| ceiling M exact det | poiseuille | bf16 | 256 | 1.9 | 0.01 | 0.000274 | +0.524 | None | 0.000144 |  |
| ceiling M exact dith | poiseuille | bf16 | 256 | 1.9 | 0.01 | 0.000274 | +10.6 | 5.8e+00 | 0.00291 |  |
| ceiling R exact det | poiseuille | fp16 | 128 | 1.99 | 0.000654313 | 0.000838 | -0.318 | None | 0.000266 |  |
| ceiling M exact det | poiseuille | bf16 | 128 | 1.9 | 0.01 | 0.0011 | +0.509 | None | 0.000558 |  |
| ceiling M exact dith | poiseuille | bf16 | 128 | 1.9 | 0.01 | 0.0011 | +0.508 | 1.9e-04 | 0.000557 |  |
| ceiling R exact det | poiseuille | bf16 | 128 | 1.9 | 0.00685307 | 0.0011 | +1.2 | None | 0.00132 |  |
| ceiling K exact det | kolmogorov | bf16 | 256 | 1.9 | 0.01 | 0.00135 | +0.305 | None | 0.000413 |  |
| ceiling K exact dith | kolmogorov | bf16 | 256 | 1.9 | 0.01 | 0.00135 | +0.306 | 2.9e-04 | 0.000414 |  |
| ceiling R exact det | kolmogorov | bf16 | 256 | 1.9 | 0.000342654 | 0.00135 | -0.000211 | None | 2.85e-07 |  |
| ceiling R exact det | kolmogorov | bf16 | 256 | 1.9 | 0.00342654 | 0.00135 | +7.49 | None | 0.0101 |  |
| ceiling M exact dith | poiseuille | bf16 | 32 | 1.99 | 0.01 | 0.00168 | +4.74 | 5.1e+00 | 0.00794 |  |
| ceiling R exact det | poiseuille | bf16 | 32 | 1.99 | 0.00261725 | 0.00168 | +79.2 | None | 0.133 |  |
| ceiling M exact det | poiseuille | bf16 | 256 | 1.5 | 0.01 | 0.00174 | +0.504 | None | 0.000875 |  |
| ceiling M exact dith | poiseuille | bf16 | 256 | 1.5 | 0.01 | 0.00174 | +0.505 | 1.2e-03 | 0.000877 |  |
| replicas dense full | shear | bf16 | 64 | 1.99 | 0.01 | 0.00207 | -0.113 | 4.9e-01 | 0.000234 |  |
| ceiling R exact det | kolmogorov | fp16 | 128 | 1.99 | 0.000654313 | 0.00413 | +0.0768 | None | 0.000318 |  |
| ceiling M exact det | poiseuille | bf16 | 64 | 1.9 | 0.01 | 0.00439 | +0.479 | None | 0.0021 |  |
| ceiling M exact dith | poiseuille | bf16 | 64 | 1.9 | 0.01 | 0.00439 | +0.478 | 2.3e-04 | 0.0021 |  |
| ceiling U exact det | poiseuille | bf16 | 64 | 1.9 | 0.001 | 0.00439 | -0.00445 | None | 1.95e-05 |  |
| ceiling R exact det | poiseuille | bf16 | 64 | 1.9 | 0.0137061 | 0.00439 | +0.0782 | None | 0.000343 |  |
| ceiling K exact det | kolmogorov | bf16 | 128 | 1.9 | 0.01 | 0.00541 | +0.3 | None | 0.00162 |  |
| ceiling K exact dith | kolmogorov | bf16 | 128 | 1.9 | 0.01 | 0.00541 | -0.257 | 3.3e-01 | 0.00139 |  |
| ceiling U exact det | kolmogorov | bf16 | 128 | 1.9 | 0.001 | 0.00541 | +0.00111 | None | 5.98e-06 |  |
| ceiling R exact det | kolmogorov | bf16 | 128 | 1.9 | 0.000685307 | 0.00541 | -0.000644 | None | 3.49e-06 |  |
| ceiling M exact det | poiseuille | bf16 | 16 | 1.99 | 0.01 | 0.0067 | +3.79 | None | 0.0254 |  |
| ceiling M exact dith | poiseuille | bf16 | 16 | 1.99 | 0.01 | 0.0067 | +4.54 | 4.6e+00 | 0.0304 |  |
| ceiling M exact det | poiseuille | bf16 | 128 | 1.5 | 0.01 | 0.00694 | +0.419 | None | 0.00291 |  |
| ceiling M exact dith | poiseuille | bf16 | 128 | 1.5 | 0.01 | 0.00694 | +0.444 | 1.0e-02 | 0.00309 |  |
| ceiling R exact det | poiseuille | bf16 | 128 | 1.5 | 0.00434028 | 0.00694 | +25.5 | None | 0.177 |  |
| replicas dense full | shear | bf16 | 32 | 1.99 | 0.02 | 0.00827 | +0.408 | 4.3e-01 | 0.00337 |  |
| ceiling K exact det | kolmogorov | bf16 | 32 | 1.99 | 0.01 | 0.00827 | +0.251 | None | 0.00208 |  |
| ceiling K exact dith | kolmogorov | bf16 | 32 | 1.99 | 0.01 | 0.00827 | +0.0438 | 2.1e-01 | 0.000362 |  |
| ceiling R exact det | kolmogorov | bf16 | 32 | 1.99 | 0.000261725 | 0.00827 | -0.344 | None | 0.00285 |  |
| ceiling K exact det | kolmogorov | bf16 | 256 | 1.5 | 0.01 | 0.00857 | +0.308 | None | 0.00264 |  |
| ceiling K exact dith | kolmogorov | bf16 | 256 | 1.5 | 0.01 | 0.00857 | +0.307 | 8.8e-04 | 0.00263 |  |
| ceiling R exact det | poiseuille | fp16 | 128 | 1.9 | 0.000685307 | 0.00877 | -0.294 | None | 0.00258 |  |
| ceiling R exact det | kolmogorov | fp16 | 256 | 1.9 | 0.000342654 | 0.0108 | +7.66 | None | 0.0829 |  |
| ceiling R exact det | poiseuille | fp16 | 32 | 1.99 | 0.000261725 | 0.0134 | +0.942 | None | 0.0126 |  |
| stagnation S | shear | fp16 | 64 | 1.99 | 0.01 | 0.0165 | -0.36 | 3.3e-01 | 0.00595 | late [0.2,4] -8.73e-01 |
| ceiling R exact det | kolmogorov | fp16 | 64 | 1.99 | 0.00130863 | 0.0165 | -0.481 | None | 0.00795 |  |
| ceiling M exact dith | poiseuille | bf16 | 32 | 1.9 | 0.01 | 0.0175 | -0.279 | 4.0e-01 | 0.00489 |  |
| ceiling R exact det | poiseuille | bf16 | 32 | 1.9 | 0.00274123 | 0.0175 | +0.308 | None | 0.0054 |  |
| ceiling K exact det | kolmogorov | bf16 | 64 | 1.9 | 0.01 | 0.0216 | +0.281 | None | 0.00608 |  |
| ceiling R exact det | kolmogorov | bf16 | 64 | 1.9 | 0.0137061 | 0.0216 | -0.0644 | None | 0.00139 |  |
| ceiling M exact dith | poiseuille | bf16 | 8 | 1.99 | 0.01 | 0.0268 | -0.466 | 1.6e-02 | 0.0125 |  |
| ceiling R exact det | poiseuille | bf16 | 8 | 1.99 | 0.010469 | 0.0268 | -0.475 | None | 0.0127 |  |
| ceiling M exact det | poiseuille | bf16 | 64 | 1.5 | 0.01 | 0.0278 | +0.767 | None | 0.0213 |  |
| ceiling M exact dith | poiseuille | bf16 | 64 | 1.5 | 0.01 | 0.0278 | +0.443 | 1.2e-01 | 0.0123 |  |
| ceiling R exact det | poiseuille | bf16 | 64 | 1.5 | 0.00868056 | 0.0278 | +0.519 | None | 0.0144 |  |
| ceiling R exact det | poiseuille | bf16 | 64 | 1.5 | 0.0868056 | 0.0278 | +1.17 | None | 0.0324 |  |
| replicas dense full | shear | fp16 | 32 | 1.995 | 0.01 | 0.033 | -0.435 | 1.5e-01 | 0.0144 |  |
| ceiling K exact det | kolmogorov | bf16 | 16 | 1.99 | 0.01 | 0.0331 | +0.152 | None | 0.00504 |  |
| ceiling K exact dith | kolmogorov | bf16 | 16 | 1.99 | 0.01 | 0.0331 | -0.137 | 1.7e-01 | 0.00452 |  |
| ceiling R exact det | kolmogorov | bf16 | 16 | 1.99 | 0.00523451 | 0.0331 | +0.0586 | None | 0.00194 |  |
| ceiling K exact det | kolmogorov | bf16 | 128 | 1.5 | 0.01 | 0.0343 | +0.783 | None | 0.0268 |  |
| ceiling K exact dith | kolmogorov | bf16 | 128 | 1.5 | 0.01 | 0.0343 | -0.488 | 1.7e-01 | 0.0167 |  |
| ceiling R exact det | kolmogorov | bf16 | 128 | 1.5 | 0.00434028 | 0.0343 | +1.94 | None | 0.0665 |  |
| ceiling U exact det | poiseuille | fp16 | 64 | 1.9 | 0.001 | 0.0351 | -0.393 | None | 0.0138 |  |
| ceiling U exact det | poiseuille | fp16 | 64 | 1.9 | 0.03 | 0.0351 | +0.33 | None | 0.0116 |  |
| ceiling U exact det | kolmogorov | fp16 | 128 | 1.9 | 0.001 | 0.0433 | -0.401 | None | 0.0174 |  |
| ceiling U exact det | kolmogorov | fp16 | 128 | 1.9 | 0.03 | 0.0433 | +0.246 | None | 0.0106 |  |
| ceiling R exact det | kolmogorov | fp16 | 128 | 1.9 | 0.000685307 | 0.0433 | -0.0332 | None | 0.00144 |  |
| stagnation S | shear | bf16 | 64 | 1.8 | 0.01 | 0.0457 | -0.169 | 2.6e-01 | 0.00771 | late [0.2,4] -1.01e+00 |
| ceiling R exact det | poiseuille | fp16 | 16 | 1.99 | 0.000523451 | 0.0536 | +0.403 | None | 0.0216 |  |
| ceiling M exact det | poiseuille | fp16 | 128 | 1.5 | 0.01 | 0.0556 | +13.3 | None | 0.739 |  |
| ceiling M exact dith | poiseuille | fp16 | 128 | 1.5 | 0.01 | 0.0556 | +9.73 | 5.8e+00 | 0.541 |  |
| ceiling R exact det | poiseuille | fp16 | 128 | 1.5 | 0.00434028 | 0.0556 | -0.152 | None | 0.00847 |  |
| ceiling R exact det | poiseuille | fp16 | 128 | 1.5 | 0.0434028 | 0.0556 | +0.86 | None | 0.0478 |  |
| replicas dense full | shear | fp16 | 32 | 1.99 | 0.01 | 0.0661 | +0.425 | 3.3e-01 | 0.0281 |  |
| stagnation S | shear | fp16 | 32 | 1.99 | 0.01 | 0.0661 | -0.119 | 3.1e-01 | 0.00789 | late [0.2,4] -9.46e-01 |
| ceiling R exact det | kolmogorov | fp16 | 32 | 1.99 | 0.00261725 | 0.0661 | -0.433 | None | 0.0287 |  |
| ceiling K rest dith | kolmogorov | fp16 | 256 | 1.5 | 0.01 | 0.0685 | -0.45 | 1.2e-01 | 0.0308 |  |
| ceiling K exact det | kolmogorov | fp16 | 256 | 1.5 | 0.01 | 0.0685 | +6.79 | None | 0.465 |  |
| ceiling K exact dith | kolmogorov | fp16 | 256 | 1.5 | 0.01 | 0.0685 | +6.87 | 6.7e+00 | 0.471 |  |
| ceiling R exact det | kolmogorov | fp16 | 256 | 1.5 | 0.0217014 | 0.0685 | +1.04 | None | 0.0711 |  |
| ceiling M exact det | poiseuille | bf16 | 16 | 1.9 | 0.01 | 0.0702 | +0.0705 | None | 0.00495 |  |
| ceiling M exact dith | poiseuille | bf16 | 16 | 1.9 | 0.01 | 0.0702 | +1.38 | 1.2e+00 | 0.097 |  |
| ceiling R exact det | poiseuille | bf16 | 16 | 1.9 | 0.00548246 | 0.0702 | +1.04 | None | 0.0728 |  |
| ceiling A exact dith | poiseuille | bf16 | 16 | 1.9 | 0.0057735 | 0.0702 | +1 | 1.3e-01 | 0.0703 |  |
| ceiling A exact det | poiseuille | bf16 | 16 | 1.9 | 0.011547 | 0.0702 | +0.0837 | None | 0.00587 |  |
| ceiling A exact dith | poiseuille | bf16 | 16 | 1.9 | 0.011547 | 0.0702 | +0.155 | 3.1e-01 | 0.0109 |  |
| ceiling A rest det | poiseuille | bf16 | 16 | 1.9 | 0.0288675 | 0.0702 | +6.26 | None | 0.439 |  |
| ceiling A rest dith | poiseuille | bf16 | 16 | 1.9 | 0.0288675 | 0.0702 | +0.86 | 1.8e+00 | 0.0604 |  |
| ceiling A exact det | poiseuille | bf16 | 16 | 1.9 | 0.0288675 | 0.0702 | -0.267 | None | 0.0187 |  |
| stagnation S | shear | fp16 | 64 | 1.95 | 0.01 | 0.0844 | +1.91 | 1.7e-01 | 0.162 | late [0.2,4] -9.00e-01 |
| ceiling A exact det | kolmogorov | bf16 | 32 | 1.9 | 0.011547 | 0.0866 | +0.0634 | None | 0.00549 |  |
| ceiling A exact dith | kolmogorov | bf16 | 32 | 1.9 | 0.011547 | 0.0866 | +0.0577 | 5.6e-03 | 0.005 |  |
| ceiling M exact det | poiseuille | bf16 | 32 | 1.5 | 0.01 | 0.111 | +0.168 | None | 0.0187 |  |
| ceiling M exact dith | poiseuille | bf16 | 32 | 1.5 | 0.01 | 0.111 | +0.144 | 6.2e-04 | 0.016 |  |
| ceiling U exact det | poiseuille | bf16 | 32 | 1.5 | 0.001 | 0.111 | +0.00695 | None | 0.000773 |  |
| ceiling U exact det | poiseuille | bf16 | 32 | 1.5 | 0.003 | 0.111 | +32.4 | None | 3.6 |  |
| ceiling U exact det | poiseuille | bf16 | 32 | 1.5 | 0.03 | 0.111 | +1.4 | None | 0.155 |  |
| ceiling U exact det | poiseuille | bf16 | 32 | 1.5 | 0.1 | 0.111 | +3.61 | None | 0.401 |  |
| ceiling R exact det | poiseuille | bf16 | 32 | 1.5 | 0.0173611 | 0.111 | -0.274 | None | 0.0305 |  |
| ceiling A exact det | poiseuille | bf16 | 32 | 1.5 | 0.0057735 | 0.111 | +0.465 | None | 0.0517 |  |
| ceiling A exact dith | poiseuille | bf16 | 32 | 1.5 | 0.0057735 | 0.111 | +0.638 | 1.9e-01 | 0.0709 |  |
| ceiling A exact det | poiseuille | bf16 | 32 | 1.5 | 0.011547 | 0.111 | +0.117 | None | 0.013 |  |
| ceiling A exact dith | poiseuille | bf16 | 32 | 1.5 | 0.011547 | 0.111 | -0.254 | 1.5e-01 | 0.0282 |  |
| ceiling A rest dith | poiseuille | bf16 | 32 | 1.5 | 0.0288675 | 0.111 | +1.01 | 1.0e+00 | 0.112 |  |
| ceiling A exact det | poiseuille | bf16 | 32 | 1.5 | 0.0288675 | 0.111 | +6.02 | None | 0.668 |  |
| ceiling A exact dith | poiseuille | bf16 | 32 | 1.5 | 0.0288675 | 0.111 | +2.87 | 1.3e+00 | 0.319 |  |
| ceiling A exact det | poiseuille | bf16 | 32 | 1.5 | 0.057735 | 0.111 | +2.93 | None | 0.325 |  |
| ceiling A exact dith | poiseuille | bf16 | 32 | 1.5 | 0.057735 | 0.111 | +1.94 | 7.2e-01 | 0.215 |  |
| ceiling A rest det | poiseuille | bf16 | 32 | 1.5 | 0.0866025 | 0.111 | +1.96 | None | 0.218 |  |
| ceiling A rest dith | poiseuille | bf16 | 32 | 1.5 | 0.0866025 | 0.111 | -0.0789 | 8.0e-01 | 0.00876 |  |
| ceiling A exact det | poiseuille | bf16 | 32 | 1.5 | 0.0866025 | 0.111 | -0.0199 | None | 0.00221 |  |
| ceiling A exact dith | poiseuille | bf16 | 32 | 1.5 | 0.0866025 | 0.111 | +1.24 | 1.0e+00 | 0.138 |  |
| ceiling A exact det | poiseuille | bf16 | 32 | 1.5 | 0.11547 | 0.111 | +0.0115 | None | 0.00128 |  |
| ceiling A exact dith | poiseuille | bf16 | 32 | 1.5 | 0.11547 | 0.111 | +0.515 | 2.0e-01 | 0.0572 |  |
| replicas dense full | shear | fp16 | 32 | 1.98 | 0.01 | 0.133 | +0.0139 | 1.5e-01 | 0.00185 |  |
| ceiling K exact det | kolmogorov | bf16 | 64 | 1.5 | 0.01 | 0.137 | +0.213 | None | 0.0292 |  |
| ceiling K exact dith | kolmogorov | bf16 | 64 | 1.5 | 0.01 | 0.137 | +0.157 | 1.9e-03 | 0.0216 |  |
| ceiling U exact det | kolmogorov | bf16 | 64 | 1.5 | 0.001 | 0.137 | +0.00239 | None | 0.000328 |  |
| ceiling U exact det | kolmogorov | bf16 | 64 | 1.5 | 0.003 | 0.137 | +3.65 | None | 0.5 |  |
| ceiling U exact det | kolmogorov | bf16 | 64 | 1.5 | 0.1 | 0.137 | +0.516 | None | 0.0708 |  |
| ceiling R exact det | kolmogorov | bf16 | 64 | 1.5 | 0.00868056 | 0.137 | +0.331 | None | 0.0454 |  |
| ceiling R rest det | kolmogorov | bf16 | 64 | 1.5 | 0.0868056 | 0.137 | -0.282 | None | 0.0386 |  |
| ceiling R exact det | kolmogorov | bf16 | 64 | 1.5 | 0.0868056 | 0.137 | -0.0404 | None | 0.00554 |  |
| ceiling A exact det | kolmogorov | bf16 | 64 | 1.5 | 0.0057735 | 0.137 | +1.18 | None | 0.161 |  |
| ceiling A exact dith | kolmogorov | bf16 | 64 | 1.5 | 0.0057735 | 0.137 | +0.878 | 2.3e-01 | 0.12 |  |
| ceiling A exact det | kolmogorov | bf16 | 64 | 1.5 | 0.011547 | 0.137 | -0.24 | None | 0.0328 |  |
| ceiling A exact dith | kolmogorov | bf16 | 64 | 1.5 | 0.011547 | 0.137 | -0.365 | 8.2e-02 | 0.05 |  |
| ceiling A rest dith | kolmogorov | bf16 | 64 | 1.5 | 0.0288675 | 0.137 | +0.868 | 1.0e+00 | 0.119 |  |
| ceiling A exact det | kolmogorov | bf16 | 64 | 1.5 | 0.0288675 | 0.137 | +1.36 | None | 0.186 |  |
| ceiling A exact dith | kolmogorov | bf16 | 64 | 1.5 | 0.0288675 | 0.137 | +1.24 | 1.4e+00 | 0.17 |  |
| ceiling A exact det | kolmogorov | bf16 | 64 | 1.5 | 0.057735 | 0.137 | +0.00985 | None | 0.00135 |  |
| ceiling A exact dith | kolmogorov | bf16 | 64 | 1.5 | 0.057735 | 0.137 | +1.52 | 4.0e-02 | 0.209 |  |
| ceiling A exact dith | kolmogorov | bf16 | 64 | 1.5 | 0.0866025 | 0.137 | +0.597 | 9.7e-01 | 0.0818 |  |
| ceiling A rest det | kolmogorov | bf16 | 64 | 1.5 | 0.11547 | 0.137 | +0.103 | None | 0.0141 |  |
| ceiling A exact det | kolmogorov | bf16 | 64 | 1.5 | 0.11547 | 0.137 | +0.316 | None | 0.0433 |  |
| ceiling A exact dith | kolmogorov | bf16 | 64 | 1.5 | 0.11547 | 0.137 | +0.0393 | 5.9e-01 | 0.00539 |  |
| ceiling R exact det | poiseuille | fp16 | 32 | 1.9 | 0.00274123 | 0.14 | -0.0341 | None | 0.00478 |  |
| replicas sweep | tgv | bf16 | 32 | 1.9 | 0.01 | 0.173 | -0.182 | 6.2e-03 | 0.0315 |  |
| stagnation S | shear | fp16 | 64 | 1.9 | 0.01 | 0.173 | +0.629 | 1.3e-01 | 0.109 | late [0.2,4] -7.59e-01 |
| ceiling R exact det | kolmogorov | fp16 | 64 | 1.9 | 0.00137061 | 0.173 | -0.0137 | None | 0.00237 |  |
| ceiling R rest det | poiseuille | fp16 | 8 | 1.99 | 0.0010469 | 0.214 | +13.8 | None | 2.96 |  |
| ceiling R exact det | poiseuille | fp16 | 8 | 1.99 | 0.0010469 | 0.214 | +16.3 | None | 3.49 |  |
| ceiling M exact det | poiseuille | fp16 | 64 | 1.5 | 0.01 | 0.222 | -0.458 | None | 0.102 |  |
| ceiling M exact dith | poiseuille | fp16 | 64 | 1.5 | 0.01 | 0.222 | -0.194 | 1.3e-01 | 0.0432 |  |
| ceiling R exact det | poiseuille | fp16 | 64 | 1.5 | 0.00868056 | 0.222 | -0.469 | None | 0.104 |  |
| replicas sweep | shear | fp16 | 16 | 1.99 | 0.01 | 0.265 | -0.0603 | 3.3e-02 | 0.0159 |  |
| replicas dense full | shear | fp16 | 16 | 1.99 | 0.01 | 0.265 | -0.0657 | 4.7e-02 | 0.0174 |  |
| stagnation S | shear | fp16 | 16 | 1.99 | 0.01 | 0.265 | -0.18 | 7.4e-02 | 0.0477 | late [0.2,4] -2.61e-01 |
| ceiling R exact det | kolmogorov | fp16 | 16 | 1.99 | 0.000523451 | 0.265 | -0.499 | None | 0.132 |  |
| ceiling K exact det | kolmogorov | fp16 | 128 | 1.5 | 0.01 | 0.274 | -0.000882 | None | 0.000242 |  |
| ceiling K exact dith | kolmogorov | fp16 | 128 | 1.5 | 0.01 | 0.274 | +0.0807 | 2.4e-01 | 0.0221 |  |
| ceiling R exact det | kolmogorov | fp16 | 128 | 1.5 | 0.00434028 | 0.274 | -0.174 | None | 0.0478 |  |
| ceiling R exact det | kolmogorov | fp16 | 128 | 1.5 | 0.0434028 | 0.274 | +7.58 | None | 2.08 |  |
| stagnation S | shear | fp16 | 32 | 1.95 | 0.01 | 0.337 | -0.429 | 5.0e-02 | 0.145 | late [0.2,4] +1.93e-01 |
| ceiling M exact det | poiseuille | bf16 | 16 | 1.5 | 0.01 | 0.444 | -0.241 | None | 0.107 |  |
| ceiling M exact dith | poiseuille | bf16 | 16 | 1.5 | 0.01 | 0.444 | -0.161 | 7.3e-02 | 0.0715 |  |
| ceiling R rest det | poiseuille | bf16 | 16 | 1.5 | 0.0347222 | 0.444 | -0.487 | None | 0.216 |  |
| ceiling R exact det | poiseuille | bf16 | 16 | 1.5 | 0.0347222 | 0.444 | +0.0043 | None | 0.00191 |  |
| ceiling K exact det | kolmogorov | bf16 | 32 | 1.5 | 0.01 | 0.548 | -0.4 | None | 0.22 |  |
| ceiling K exact dith | kolmogorov | bf16 | 32 | 1.5 | 0.01 | 0.548 | -0.235 | 1.1e-01 | 0.129 |  |
| ceiling R exact det | kolmogorov | bf16 | 32 | 1.5 | 0.0173611 | 0.548 | -0.00732 | None | 0.00401 |  |
| ceiling M exact det | poiseuille | fp16 | 16 | 1.9 | 0.01 | 0.561 | -0.451 | None | 0.253 |  |
| ceiling M exact dith | poiseuille | fp16 | 16 | 1.9 | 0.01 | 0.561 | -0.45 | 3.7e-04 | 0.253 |  |
| ceiling R rest det | poiseuille | fp16 | 16 | 1.9 | 0.00548246 | 0.561 | -0.426 | None | 0.239 |  |
| ceiling R exact det | poiseuille | fp16 | 16 | 1.9 | 0.00548246 | 0.561 | -0.426 | None | 0.239 |  |
| ceiling R rest det | poiseuille | fp16 | 16 | 1.9 | 0.0548246 | 0.561 | -0.374 | None | 0.21 |  |
| ceiling R exact det | poiseuille | fp16 | 16 | 1.9 | 0.0548246 | 0.561 | -0.39 | None | 0.219 |  |
| ceiling A rest det | poiseuille | fp16 | 16 | 1.9 | 0.0057735 | 0.561 | -0.455 | None | 0.255 |  |
| ceiling A rest dith | poiseuille | fp16 | 16 | 1.9 | 0.0057735 | 0.561 | -0.455 | 1.9e-04 | 0.256 |  |
| ceiling A exact det | poiseuille | fp16 | 16 | 1.9 | 0.0057735 | 0.561 | -0.456 | None | 0.256 |  |
| ceiling A exact dith | poiseuille | fp16 | 16 | 1.9 | 0.0057735 | 0.561 | -0.496 | 4.0e-02 | 0.278 |  |
| ceiling A rest det | poiseuille | fp16 | 16 | 1.9 | 0.0288675 | 0.561 | -0.343 | None | 0.192 |  |
| ceiling A rest dith | poiseuille | fp16 | 16 | 1.9 | 0.0288675 | 0.561 | -0.367 | 1.2e-02 | 0.206 |  |
| ceiling A exact det | poiseuille | fp16 | 16 | 1.9 | 0.0288675 | 0.561 | -0.144 | None | 0.0807 |  |
| ceiling A exact dith | poiseuille | fp16 | 16 | 1.9 | 0.0288675 | 0.561 | -0.297 | 6.4e-02 | 0.166 |  |
| ceiling A rest det | poiseuille | fp16 | 16 | 1.9 | 0.057735 | 0.561 | -0.405 | None | 0.227 |  |
| ceiling A rest dith | poiseuille | fp16 | 16 | 1.9 | 0.057735 | 0.561 | -0.396 | 1.7e-02 | 0.222 |  |
| ceiling A exact det | poiseuille | fp16 | 16 | 1.9 | 0.057735 | 0.561 | -0.374 | None | 0.21 |  |
| ceiling A exact dith | poiseuille | fp16 | 16 | 1.9 | 0.057735 | 0.561 | -0.401 | 1.0e-02 | 0.225 |  |
| ceiling A rest det | poiseuille | fp16 | 16 | 1.9 | 0.11547 | 0.561 | -0.399 | None | 0.224 |  |
| ceiling A rest dith | poiseuille | fp16 | 16 | 1.9 | 0.11547 | 0.561 | -0.398 | 6.0e-04 | 0.223 |  |
| ceiling A exact det | poiseuille | fp16 | 16 | 1.9 | 0.11547 | 0.561 | -0.397 | None | 0.223 |  |
| ceiling A exact dith | poiseuille | fp16 | 16 | 1.9 | 0.11547 | 0.561 | -0.386 | 1.6e-02 | 0.217 |  |
| replicas sweep | shear | fp16 | 32 | 1.9 | 0.01 | 0.693 | -0.169 | 4.4e-03 | 0.117 |  |
| replicas dense full | shear | fp16 | 32 | 1.9 | 0.01 | 0.693 | -0.167 | 3.3e-03 | 0.115 |  |
| stagnation S | shear | fp16 | 32 | 1.9 | 0.01 | 0.693 | -0.166 | 4.3e-03 | 0.115 | late [0.2,4] -2.00e-01 |
| ceiling K exact det | kolmogorov | fp16 | 32 | 1.9 | 0.01 | 0.693 | -0.478 | None | 0.331 |  |
| ceiling R rest det | kolmogorov | fp16 | 32 | 1.9 | 0.00274123 | 0.693 | -0.072 | None | 0.0499 |  |
| ceiling R exact det | kolmogorov | fp16 | 32 | 1.9 | 0.00274123 | 0.693 | -0.0748 | None | 0.0518 |  |
| ceiling R rest det | kolmogorov | fp16 | 32 | 1.9 | 0.0274123 | 0.693 | -0.408 | None | 0.283 |  |
| ceiling R exact det | kolmogorov | fp16 | 32 | 1.9 | 0.0274123 | 0.693 | -0.444 | None | 0.308 |  |
| ceiling A rest det | kolmogorov | fp16 | 32 | 1.9 | 0.0057735 | 0.693 | -0.368 | None | 0.255 |  |
| ceiling A rest dith | kolmogorov | fp16 | 32 | 1.9 | 0.0057735 | 0.693 | -0.366 | 5.4e-04 | 0.254 |  |
| ceiling A exact det | kolmogorov | fp16 | 32 | 1.9 | 0.0057735 | 0.693 | -0.365 | None | 0.253 |  |
| ceiling A exact dith | kolmogorov | fp16 | 32 | 1.9 | 0.0057735 | 0.693 | -0.366 | 6.0e-04 | 0.254 |  |
| ceiling A rest det | kolmogorov | fp16 | 32 | 1.9 | 0.011547 | 0.693 | -0.397 | None | 0.275 |  |
| ceiling A rest dith | kolmogorov | fp16 | 32 | 1.9 | 0.011547 | 0.693 | -0.392 | 4.4e-03 | 0.272 |  |
| ceiling A exact det | kolmogorov | fp16 | 32 | 1.9 | 0.011547 | 0.693 | -0.397 | None | 0.275 |  |
| ceiling A exact dith | kolmogorov | fp16 | 32 | 1.9 | 0.011547 | 0.693 | -0.396 | 2.8e-04 | 0.275 |  |
| ceiling A rest det | kolmogorov | fp16 | 32 | 1.9 | 0.0288675 | 0.693 | -0.433 | None | 0.3 |  |
| ceiling A rest dith | kolmogorov | fp16 | 32 | 1.9 | 0.0288675 | 0.693 | -0.433 | 9.2e-05 | 0.3 |  |
| ceiling A exact det | kolmogorov | fp16 | 32 | 1.9 | 0.0288675 | 0.693 | -0.398 | None | 0.276 |  |
| ceiling A exact dith | kolmogorov | fp16 | 32 | 1.9 | 0.0288675 | 0.693 | -0.433 | 9.4e-05 | 0.3 |  |
| ceiling A rest det | kolmogorov | fp16 | 32 | 1.9 | 0.057735 | 0.693 | -0.447 | None | 0.31 |  |
| ceiling A rest dith | kolmogorov | fp16 | 32 | 1.9 | 0.057735 | 0.693 | -0.448 | 1.1e-04 | 0.31 |  |
| ceiling A exact det | kolmogorov | fp16 | 32 | 1.9 | 0.057735 | 0.693 | -0.457 | None | 0.317 |  |
| ceiling A exact dith | kolmogorov | fp16 | 32 | 1.9 | 0.057735 | 0.693 | -0.449 | 1.2e-03 | 0.311 |  |
| ceiling A rest det | kolmogorov | fp16 | 32 | 1.9 | 0.0866025 | 0.693 | -0.408 | None | 0.283 |  |
| ceiling A rest dith | kolmogorov | fp16 | 32 | 1.9 | 0.0866025 | 0.693 | -0.406 | 6.5e-04 | 0.281 |  |
| ceiling A exact det | kolmogorov | fp16 | 32 | 1.9 | 0.0866025 | 0.693 | -0.392 | None | 0.272 |  |
| ceiling A exact dith | kolmogorov | fp16 | 32 | 1.9 | 0.0866025 | 0.693 | -0.394 | 4.1e-03 | 0.273 |  |
| ceiling A rest det | kolmogorov | fp16 | 32 | 1.9 | 0.11547 | 0.693 | -0.45 | None | 0.312 |  |
| ceiling A rest dith | kolmogorov | fp16 | 32 | 1.9 | 0.11547 | 0.693 | -0.451 | 3.7e-04 | 0.312 |  |
| ceiling A exact det | kolmogorov | fp16 | 32 | 1.9 | 0.11547 | 0.693 | -0.439 | None | 0.304 |  |
| ceiling A exact dith | kolmogorov | fp16 | 32 | 1.9 | 0.11547 | 0.693 | -0.445 | 3.3e-03 | 0.308 |  |
| stagnation S | shear | bf16 | 16 | 1.8 | 0.01 | 0.731 | -0.423 | 3.0e-02 | 0.309 | late [0.2,4] -3.97e-01 |
| poiseuille v2 | poiseuille | fp16 | 32 | 1.5 | 0.01 | 0.889 | -0.204 | None | 0.182 |  |
| ceiling M rest det | poiseuille | fp16 | 32 | 1.5 | 0.01 | 0.889 | -0.204 | None | 0.182 |  |
| ceiling M rest dith | poiseuille | fp16 | 32 | 1.5 | 0.01 | 0.889 | -0.206 | 8.4e-04 | 0.183 |  |
| ceiling M exact det | poiseuille | fp16 | 32 | 1.5 | 0.01 | 0.889 | -0.178 | None | 0.158 |  |
| ceiling M exact dith | poiseuille | fp16 | 32 | 1.5 | 0.01 | 0.889 | -0.123 | 3.3e-02 | 0.11 |  |
| ceiling U rest det | poiseuille | fp16 | 32 | 1.5 | 0.001 | 0.889 | -0.0703 | None | 0.0625 |  |
| ceiling U exact det | poiseuille | fp16 | 32 | 1.5 | 0.001 | 0.889 | -0.0749 | None | 0.0666 |  |
| ceiling U rest det | poiseuille | fp16 | 32 | 1.5 | 0.003 | 0.889 | -0.234 | None | 0.208 |  |
| ceiling U exact det | poiseuille | fp16 | 32 | 1.5 | 0.003 | 0.889 | -0.00305 | None | 0.00271 |  |
| ceiling U rest det | poiseuille | fp16 | 32 | 1.5 | 0.03 | 0.889 | -0.429 | None | 0.382 |  |
| ceiling U exact det | poiseuille | fp16 | 32 | 1.5 | 0.03 | 0.889 | -0.439 | None | 0.39 |  |
| ceiling U rest det | poiseuille | fp16 | 32 | 1.5 | 0.1 | 0.889 | -0.358 | None | 0.318 |  |
| ceiling U exact det | poiseuille | fp16 | 32 | 1.5 | 0.1 | 0.889 | -0.000976 | None | 0.000867 |  |
| ceiling R rest det | poiseuille | fp16 | 32 | 1.5 | 0.0173611 | 0.889 | -0.114 | None | 0.102 |  |
| ceiling R exact det | poiseuille | fp16 | 32 | 1.5 | 0.0173611 | 0.889 | -0.0623 | None | 0.0554 |  |
| ceiling A rest det | poiseuille | fp16 | 32 | 1.5 | 0.0057735 | 0.889 | -0.304 | None | 0.27 |  |
| ceiling A rest dith | poiseuille | fp16 | 32 | 1.5 | 0.0057735 | 0.889 | -0.304 | 1.6e-04 | 0.27 |  |
| ceiling A exact det | poiseuille | fp16 | 32 | 1.5 | 0.0057735 | 0.889 | -0.237 | None | 0.211 |  |
| ceiling A exact dith | poiseuille | fp16 | 32 | 1.5 | 0.0057735 | 0.889 | -0.192 | 6.3e-02 | 0.171 |  |
| ceiling A rest det | poiseuille | fp16 | 32 | 1.5 | 0.011547 | 0.889 | -0.309 | None | 0.275 |  |
| ceiling A rest dith | poiseuille | fp16 | 32 | 1.5 | 0.011547 | 0.889 | -0.308 | 1.0e-03 | 0.274 |  |
| ceiling A exact det | poiseuille | fp16 | 32 | 1.5 | 0.011547 | 0.889 | -0.286 | None | 0.255 |  |
| ceiling A exact dith | poiseuille | fp16 | 32 | 1.5 | 0.011547 | 0.889 | -0.285 | 1.6e-03 | 0.254 |  |
| ceiling A rest det | poiseuille | fp16 | 32 | 1.5 | 0.0288675 | 0.889 | -0.406 | None | 0.361 |  |
| ceiling A rest dith | poiseuille | fp16 | 32 | 1.5 | 0.0288675 | 0.889 | -0.421 | 8.8e-03 | 0.374 |  |
| ceiling A exact det | poiseuille | fp16 | 32 | 1.5 | 0.0288675 | 0.889 | -0.318 | None | 0.283 |  |
| ceiling A exact dith | poiseuille | fp16 | 32 | 1.5 | 0.0288675 | 0.889 | -0.353 | 2.5e-02 | 0.313 |  |
| ceiling A rest det | poiseuille | fp16 | 32 | 1.5 | 0.057735 | 0.889 | -0.439 | None | 0.39 |  |
| ceiling A rest dith | poiseuille | fp16 | 32 | 1.5 | 0.057735 | 0.889 | -0.432 | 3.5e-03 | 0.384 |  |
| ceiling A exact det | poiseuille | fp16 | 32 | 1.5 | 0.057735 | 0.889 | -0.42 | None | 0.373 |  |
| ceiling A exact dith | poiseuille | fp16 | 32 | 1.5 | 0.057735 | 0.889 | -0.416 | 3.9e-03 | 0.37 |  |
| ceiling A rest det | poiseuille | fp16 | 32 | 1.5 | 0.0866025 | 0.889 | -0.265 | None | 0.235 |  |
| ceiling A rest dith | poiseuille | fp16 | 32 | 1.5 | 0.0866025 | 0.889 | -0.277 | 5.0e-03 | 0.246 |  |
| ceiling A exact det | poiseuille | fp16 | 32 | 1.5 | 0.0866025 | 0.889 | -0.263 | None | 0.234 |  |
| ceiling A exact dith | poiseuille | fp16 | 32 | 1.5 | 0.0866025 | 0.889 | -0.196 | 6.4e-02 | 0.174 |  |
| ceiling A rest det | poiseuille | fp16 | 32 | 1.5 | 0.11547 | 0.889 | -0.435 | None | 0.387 |  |
| ceiling A rest dith | poiseuille | fp16 | 32 | 1.5 | 0.11547 | 0.889 | -0.436 | 2.0e-03 | 0.388 |  |
| ceiling A exact det | poiseuille | fp16 | 32 | 1.5 | 0.11547 | 0.889 | -0.43 | None | 0.382 |  |
| ceiling A exact dith | poiseuille | fp16 | 32 | 1.5 | 0.11547 | 0.889 | -0.324 | 1.1e-01 | 0.288 |  |
| ceiling K exact dith | kolmogorov | fp32 | 128 | 1.99 | 0.01 | 33.9 | -0.127 | 5.9e-02 | 4.3 |  |

## Mechanism variants (decaying, stagnation group A)

| variant | prec | N | omega | chi | err | c |
|---|---|---|---|---|---|---|
| accum | fp16 | 32 | 1.9 | 0.693 | -0.915 | 0.634 |
| accum-mom-sr | fp16 | 32 | 1.9 | 0.693 | -0.322 | 0.223 |
| mom-sr | fp16 | 32 | 1.9 | 0.693 | -0.0626 | 0.0433 |
| accum | fp16 | 16 | 1.99 | 0.265 | -0.525 | 0.139 |
| accum-mom-sr | fp16 | 16 | 1.99 | 0.265 | -0.573 | 0.151 |
| mom-sr | fp16 | 16 | 1.99 | 0.265 | +0.0278 | 0.00736 |
| accum | fp16 | 32 | 1.99 | 0.0661 | -0.637 | 0.0421 |
| accum-mom-sr | fp16 | 32 | 1.99 | 0.0661 | -0.531 | 0.0351 |
| mom-sr | fp16 | 32 | 1.99 | 0.0661 | +0.00846 | 0.000559 |
| accum | bf16 | 32 | 1.9 | 0.0866 | -1.01 | 0.0878 |
| accum-mom-sr | bf16 | 32 | 1.9 | 0.0866 | -1 | 0.0868 |
| mom-sr | bf16 | 32 | 1.9 | 0.0866 | -0.715 | 0.0619 |
| accum | bf16 | 16 | 1.99 | 0.0331 | -1.04 | 0.0343 |
| accum-mom-sr | bf16 | 16 | 1.99 | 0.0331 | -0.989 | 0.0327 |
| mom-sr | bf16 | 16 | 1.99 | 0.0331 | -1.18 | 0.039 |
| accum | bf16 | 32 | 1.99 | 0.00827 | -1.03 | 0.00854 |
| accum-mom-sr | bf16 | 32 | 1.99 | 0.00827 | -1.01 | 0.00831 |
| mom-sr | bf16 | 32 | 1.99 | 0.00827 | -0.521 | 0.00431 |
| mom-sr | fp32 | 128 | 1.9 | 355 | -0.000798 | 0.283 |
