## A. fp32 rounded weights: coefficient error alone (fp64 arithmetic, fp32 coefficients)

| case | relax | measured | predicted |
|---|---|---|---|
| shear N=32 omega=1.9 | omega | -4.13e-05 | -4.13e-05 |
| shear N=32 omega=1.9 | sigma | -4.16e-05 | -4.16e-05 |
| tgv N=32 omega=1.9 | omega | -2.05e-05 | -2.05e-05 |
| tgv N=32 omega=1.9 | sigma | -2.08e-05 | -2.08e-05 |

## B. bf16 SR, sigma, int36, shear N=16 omega=1.99: amplitude and the u^2 terms

| U | equilibrium | replicas | measured | +- (1 s.e.) | predicted |
|---|---|---|---|---|---|
| 0.005 | full | 64 | +5.88e-03 | 9.9e-03 | +9.81e-04 |
| 0.01 | full | 64 | +4.31e-02 | 1.1e-02 | +9.81e-04 |
| 0.02 | full | 64 | +9.27e-02 | 1.2e-02 | +9.81e-04 |
| 0.01 | linear | 64 | -1.70e-03 | 9.3e-03 | +9.81e-04 |

## C. fp16 RNE, int36, shear: stagnation of f_1

| N | omega | relax | u/lambda | measured | +- (1 s.e.) | predicted | f_1 unchanged | mean abs step change of f_1 (ulp) |
|---|---|---|---|---|---|---|---|---|
| 16 | 1.9 | omega | 0.36 | +1.02e-03 | 1.9e-03 | -4.11e-03 | 0.133 | 11.0 |
| 16 | 1.9 | sigma | 0.36 | +8.26e-03 | 1.6e-03 | -2.57e-04 | 0.138 | 9.1 |
| 32 | 1.9 | omega | 1.44 | -1.64e-01 | 5.6e-03 | -4.11e-03 | 0.149 | 7.9 |
| 32 | 1.9 | sigma | 1.44 | -1.66e-01 | 3.1e-03 | -2.57e-04 | 0.149 | 7.8 |
| 16 | 1.99 | omega | 3.73 | -5.39e-02 | 1.1e-01 | -2.36e-02 | 0.039 | 36.1 |
| 16 | 1.99 | sigma | 3.73 | -2.72e-02 | 7.7e-02 | +2.15e-04 | 0.043 | 39.2 |
| 32 | 1.99 | omega | 15.07 | +1.75e+00 | 4.6e-01 | -2.36e-02 | 0.038 | 35.3 |
| 32 | 1.99 | sigma | 15.07 | +2.18e+00 | 4.6e-01 | +2.15e-04 | 0.038 | 36.2 |
