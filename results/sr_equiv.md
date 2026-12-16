# SR: numpy reference vs compiled kernel (scripts/sr_equiv.py)

64 independent replicas per kernel and configuration.  Observable: shear-wave decay rate (N = 16, one decay time) or Poiseuille mean velocity (H = 16, last 2 of 12 diffusion times).  z: Welch; KS: two-sample Kolmogorov-Smirnov (asymptotic p); sd ratio = compiled / numpy.

Pooled: chi^2 = 18.5 for 23 dof; min KS p = 0.08 (Bonferroni threshold 0.05 / 23 = 0.0022).

| flow | omega | run | numpy mean | compiled mean | rel. diff | z | sd ratio | KS D | KS p |
|---|---|---|---|---|---|---|---|---|---|
| shear | 1.5 | fp16 shift=on sigma int36 sr | 8.660579e-03 | 8.663105e-03 | +2.9e-04 | +0.39 | 0.99 | 0.094 | 0.93 |
| shear | 1.9 | fp16 shift=on sigma int36 sr | 1.369513e-03 | 1.372936e-03 | +2.5e-03 | +1.09 | 1.20 | 0.203 | 0.12 |
| shear | 1.99 | fp16 shift=on sigma int36 sr | 1.313768e-04 | 1.319979e-04 | +4.7e-03 | +0.65 | 1.10 | 0.156 | 0.38 |
| shear | 1.5 | fp16 shift=on omega int36 sr | 8.671744e-03 | 8.667242e-03 | -5.2e-04 | -0.78 | 1.22 | 0.141 | 0.52 |
| shear | 1.9 | fp16 shift=on omega int36 sr | 1.368518e-03 | 1.368329e-03 | -1.4e-04 | -0.05 | 0.95 | 0.078 | 0.99 |
| shear | 1.99 | fp16 shift=on omega int36 sr | 1.281213e-04 | 1.273766e-04 | -5.8e-03 | -0.71 | 0.96 | 0.125 | 0.67 |
| shear | 1.9 | fp16 shift=on sigma rounded sr | 1.829676e-03 | 1.827954e-03 | -9.4e-04 | -0.57 | 0.94 | 0.125 | 0.67 |
| shear | 1.9 | fp16 shift=on sigma int36 sr accum=fp32 | 1.372661e-03 | 1.372678e-03 | +1.2e-05 | +0.01 | 0.88 | 0.078 | 0.99 |
| shear | 1.99 | fp64 shift=on sigma int36 rne store=fp16/sr | 1.309961e-04 | 1.309259e-04 | -5.4e-04 | -0.63 | 1.27 | 0.156 | 0.38 |
| poiseuille | 1.5 | fp16 shift=on sigma int36 sr | 6.649402e-03 | 6.654696e-03 | +8.0e-04 | +1.16 | 0.87 | 0.203 | 0.12 |
| poiseuille | 1.9 | fp16 shift=on sigma int36 sr | 6.607630e-03 | 6.592471e-03 | -2.3e-03 | -1.04 | 1.02 | 0.094 | 0.93 |
| shear | 1.5 | bf16 shift=on sigma int36 sr | 8.635058e-03 | 8.675617e-03 | +4.7e-03 | +0.74 | 1.01 | 0.141 | 0.52 |
| shear | 1.9 | bf16 shift=on sigma int36 sr | 1.391228e-03 | 1.411918e-03 | +1.5e-02 | +0.85 | 1.27 | 0.172 | 0.27 |
| shear | 1.99 | bf16 shift=on sigma int36 sr | 1.452934e-04 | 1.631109e-04 | +1.2e-01 | +1.87 | 1.28 | 0.203 | 0.12 |
| shear | 1.5 | bf16 shift=on omega int36 sr | 8.681976e-03 | 8.704696e-03 | +2.6e-03 | +0.48 | 0.84 | 0.156 | 0.38 |
| shear | 1.9 | bf16 shift=on omega int36 sr | 1.376414e-03 | 1.435418e-03 | +4.3e-02 | +2.42 | 0.96 | 0.219 | 0.08 |
| shear | 1.99 | bf16 shift=on omega int36 sr | 1.306391e-04 | 1.230458e-04 | -5.8e-02 | -0.63 | 0.90 | 0.188 | 0.19 |
| shear | 1.9 | bf16 shift=on sigma rounded sr | -2.268709e-03 | -2.272667e-03 | +1.7e-03 | -0.15 | 1.07 | 0.062 | 1.00 |
| shear | 1.9 | bf16 shift=on sigma int36 sr accum=fp32 | 1.387533e-03 | 1.399266e-03 | +8.5e-03 | +0.65 | 0.80 | 0.172 | 0.27 |
| shear | 1.99 | fp64 shift=on sigma int36 rne store=bf16/sr | 1.327190e-04 | 1.330697e-04 | +2.6e-03 | +0.43 | 1.19 | 0.141 | 0.52 |
| poiseuille | 1.5 | bf16 shift=on sigma int36 sr | 6.676020e-03 | 6.702887e-03 | +4.0e-03 | +0.73 | 1.16 | 0.109 | 0.82 |
| poiseuille | 1.9 | bf16 shift=on sigma int36 sr | 6.658387e-03 | 6.690755e-03 | +4.9e-03 | +0.30 | 0.98 | 0.141 | 0.52 |
| shear | 1.9 | fp32 shift=on sigma rounded sr | 1.370153e-03 | 1.370153e-03 | +4.1e-08 | +0.16 | 0.97 | 0.078 | 0.99 |
