### shear N=32 omega=1.9 (3000 steps, U=0.01, fp64 lambda=3.3927e-04)

Replicas: fp32 RNE 4, fp32 SR 16, fp16 RNE 4, fp16 SR 16, bf16 RNE 4, bf16 SR 16.

| precision | rounding | shift | relax | weights | measured | +- (1 s.e.) | predicted | closed form |
|---|---|---|---|---|---|---|---|---|
| fp32 | rne | on | omega | rounded | -5.20e-05 | 6.0e-07 | -4.13e-05 | -4.16e-05 |
| fp32 | rne | on | omega | int36 | +1.73e-07 | 6.3e-07 | +2.51e-07 | +2.51e-07 |
| fp32 | rne | on | sigma | rounded | -5.27e-05 | 8.1e-07 | -4.16e-05 | -4.18e-05 |
| fp32 | rne | on | sigma | int36 | +1.67e-06 | 5.7e-07 | +1.57e-08 | +1.57e-08 |
| fp32 | sr | on | omega | rounded | -4.14e-05 | 9.0e-08 | -4.13e-05 | -4.16e-05 |
| fp32 | sr | on | omega | int36 | +2.78e-07 | 8.6e-08 | +2.51e-07 | +2.51e-07 |
| fp32 | sr | on | sigma | rounded | -4.16e-05 | 8.4e-08 | -4.16e-05 | -4.18e-05 |
| fp32 | sr | on | sigma | int36 | +8.95e-08 | 8.5e-08 | +1.57e-08 | +1.57e-08 |
| fp16 | rne | on | omega | rounded | +1.36e+00 | 5.1e-03 | +1.36e+00 | +1.37e+00 |
| fp16 | rne | on | omega | int36 | -1.51e-01 | 7.8e-03 | -4.11e-03 | -4.11e-03 |
| fp16 | rne | on | sigma | rounded | +1.36e+00 | 1.9e-03 | +1.36e+00 | +1.37e+00 |
| fp16 | rne | on | sigma | int36 | -1.66e-01 | 6.8e-03 | -2.57e-04 | -2.57e-04 |
| fp16 | sr | on | omega | rounded | +1.36e+00 | 8.8e-04 | +1.36e+00 | +1.37e+00 |
| fp16 | sr | on | omega | int36 | -4.17e-03 | 7.0e-04 | -4.11e-03 | -4.11e-03 |
| fp16 | sr | on | sigma | rounded | +1.36e+00 | 6.6e-04 | +1.36e+00 | +1.37e+00 |
| fp16 | sr | on | sigma | int36 | +5.65e-04 | 8.2e-04 | -2.57e-04 | -2.57e-04 |
| bf16 | rne | on | omega | rounded | nan | nan | -1.09e+01 | -1.09e+01 |
| bf16 | rne | on | omega | int36 | -7.60e-01 | 2.1e-01 | +1.65e-02 | +1.65e-02 |
| bf16 | rne | on | sigma | rounded | nan | nan | -1.09e+01 | -1.10e+01 |
| bf16 | rne | on | sigma | int36 | -9.36e-01 | 1.4e-01 | +1.03e-03 | +1.03e-03 |
| bf16 | sr | on | omega | rounded | nan | nan | -1.09e+01 | -1.09e+01 |
| bf16 | sr | on | omega | int36 | +1.17e-02 | 5.2e-03 | +1.65e-02 | +1.65e-02 |
| bf16 | sr | on | sigma | rounded | nan | nan | -1.09e+01 | -1.10e+01 |
| bf16 | sr | on | sigma | int36 | +7.42e-04 | 4.9e-03 | +1.03e-03 | +1.03e-03 |
| fp16 | rne | off | sigma | int36 | +1.04e-01 | 1.6e-01 | -2.57e-04 | -2.57e-04 |
| fp16 | sr | off | sigma | int36 | +2.20e-02 | 1.3e-02 | -2.57e-04 | -2.57e-04 |
| bf16 | rne | off | sigma | int36 | nan | nan | +1.03e-03 | +1.03e-03 |
| bf16 | sr | off | sigma | int36 | +1.94e-01 | 1.5e-01 | +1.03e-03 | +1.03e-03 |

### tgv N=32 omega=1.9 (1500 steps, U=0.01, fp64 lambda=6.7636e-04)

Replicas: fp32 RNE 4, fp32 SR 16, fp16 RNE 4, fp16 SR 16, bf16 RNE 4, bf16 SR 16.

| precision | rounding | shift | relax | weights | measured | +- (1 s.e.) | predicted | closed form |
|---|---|---|---|---|---|---|---|---|
| fp32 | rne | on | omega | rounded | -2.73e-05 | 3.0e-07 | -2.05e-05 | -2.07e-05 |
| fp32 | rne | on | omega | int36 | -5.45e-06 | 1.6e-06 | +2.51e-07 | +2.51e-07 |
| fp32 | rne | on | sigma | rounded | -2.76e-05 | 4.0e-07 | -2.08e-05 | -2.09e-05 |
| fp32 | rne | on | sigma | int36 | -5.79e-06 | 1.7e-06 | +1.57e-08 | +1.57e-08 |
| fp32 | sr | on | omega | rounded | -2.04e-05 | 5.3e-08 | -2.05e-05 | -2.07e-05 |
| fp32 | sr | on | omega | int36 | +2.88e-07 | 6.8e-08 | +2.51e-07 | +2.51e-07 |
| fp32 | sr | on | sigma | rounded | -2.09e-05 | 7.0e-08 | -2.08e-05 | -2.09e-05 |
| fp32 | sr | on | sigma | int36 | +1.08e-07 | 7.3e-08 | +1.57e-08 | +1.57e-08 |
| fp16 | rne | on | omega | rounded | +6.74e-01 | 4.9e-04 | +6.78e-01 | +6.82e-01 |
| fp16 | rne | on | omega | int36 | -1.09e-02 | 2.0e-03 | -4.11e-03 | -4.11e-03 |
| fp16 | rne | on | sigma | rounded | +6.78e-01 | 8.6e-04 | +6.81e-01 | +6.85e-01 |
| fp16 | rne | on | sigma | int36 | -7.20e-03 | 1.6e-03 | -2.57e-04 | -2.57e-04 |
| fp16 | sr | on | omega | rounded | +6.79e-01 | 4.3e-04 | +6.78e-01 | +6.82e-01 |
| fp16 | sr | on | omega | int36 | -3.96e-03 | 4.8e-04 | -4.11e-03 | -4.11e-03 |
| fp16 | sr | on | sigma | rounded | +6.82e-01 | 4.9e-04 | +6.81e-01 | +6.85e-01 |
| fp16 | sr | on | sigma | int36 | +1.89e-04 | 4.2e-04 | -2.57e-04 | -2.57e-04 |
| bf16 | rne | on | omega | rounded | nan | nan | -5.42e+00 | -5.46e+00 |
| bf16 | rne | on | omega | int36 | -2.01e-01 | 2.0e-02 | +1.65e-02 | +1.65e-02 |
| bf16 | rne | on | sigma | rounded | nan | nan | -5.44e+00 | -5.48e+00 |
| bf16 | rne | on | sigma | int36 | -2.23e-01 | 1.2e-02 | +1.03e-03 | +1.03e-03 |
| bf16 | sr | on | omega | rounded | nan | nan | -5.42e+00 | -5.46e+00 |
| bf16 | sr | on | omega | int36 | +1.55e-02 | 4.7e-03 | +1.65e-02 | +1.65e-02 |
| bf16 | sr | on | sigma | rounded | nan | nan | -5.44e+00 | -5.48e+00 |
| bf16 | sr | on | sigma | int36 | +3.38e-03 | 4.2e-03 | +1.03e-03 | +1.03e-03 |
| fp16 | rne | off | sigma | int36 | -7.63e-01 | 9.0e-02 | -2.57e-04 | -2.57e-04 |
| fp16 | sr | off | sigma | int36 | +7.55e-03 | 6.1e-03 | -2.57e-04 | -2.57e-04 |
| bf16 | rne | off | sigma | int36 | -1.22e+00 | 2.9e-01 | +1.03e-03 | +1.03e-03 |
| bf16 | sr | off | sigma | int36 | +3.76e-01 | 1.3e-01 | +1.03e-03 | +1.03e-03 |

### shear N=16 omega=1.99 (8000 steps, U=0.01, fp64 lambda=1.3082e-04)

Replicas: fp32 RNE 4, fp32 SR 16, fp16 RNE 64, fp16 SR 128, bf16 RNE 64, bf16 SR 128.

| precision | rounding | shift | relax | weights | measured | +- (1 s.e.) | predicted | closed form |
|---|---|---|---|---|---|---|---|---|
| fp32 | rne | on | omega | int36 | -1.03e-05 | 2.3e-06 | -9.58e-07 | -9.58e-07 |
| fp32 | rne | on | sigma | int36 | -6.74e-06 | 1.8e-06 | -2.24e-08 | -2.25e-08 |
| fp32 | sr | on | omega | int36 | -1.28e-06 | 2.6e-07 | -9.58e-07 | -9.58e-07 |
| fp32 | sr | on | sigma | int36 | +3.77e-07 | 3.6e-07 | -2.24e-08 | -2.25e-08 |
| fp16 | rne | on | omega | int36 | -8.76e-02 | 4.7e-02 | -2.36e-02 | -2.36e-02 |
| fp16 | rne | on | sigma | int36 | -1.62e-02 | 4.7e-02 | +2.15e-04 | +2.15e-04 |
| fp16 | sr | on | omega | int36 | -2.28e-02 | 9.9e-04 | -2.36e-02 | -2.36e-02 |
| fp16 | sr | on | sigma | int36 | +1.62e-03 | 9.2e-04 | +2.15e-04 | +2.15e-04 |
| bf16 | rne | on | omega | int36 | -9.37e-01 | 3.0e-02 | -2.20e-01 | -2.20e-01 |
| bf16 | rne | on | sigma | int36 | -8.89e-01 | 3.4e-02 | +9.81e-04 | +9.81e-04 |
| bf16 | sr | on | omega | int36 | -1.80e-01 | 8.9e-03 | -2.20e-01 | -2.20e-01 |
| bf16 | sr | on | sigma | int36 | +4.54e-02 | 8.2e-03 | +9.81e-04 | +9.81e-04 |
