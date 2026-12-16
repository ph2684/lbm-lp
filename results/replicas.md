# Independent RNE replicas (scripts/replicas.py)

Replicas: stochastic rounding of the exact initial populations (sub-ulp, unbiased), then RNE.  bias = lambda / lambda_64 - 1 fitted over t >= 0.2 steps (late: last 50 %); predicted: coefficient prediction (0 for the state layer).

| table | case | N | omega | U | steps | run | k (finite) | bias | s.e. | s.d. | late | predicted | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp32 shift=on omega rounded rne | 16 (16) | -5.16e-05 | 3.5e-07 | 1.4e-06 | -5.10e-05 | -4.13e-05 | -29.8 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp32 shift=on omega int36 rne | 16 (16) | +1.62e-06 | 3.9e-07 | 1.6e-06 | +1.82e-06 | +2.51e-07 | +3.5 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp32 shift=on sigma rounded rne | 16 (16) | -5.26e-05 | 3.6e-07 | 1.4e-06 | -5.21e-05 | -4.16e-05 | -30.9 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp32 shift=on sigma int36 rne | 16 (16) | +8.80e-07 | 3.2e-07 | 1.3e-06 | +8.19e-07 | +1.57e-08 | +2.7 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp16 shift=on omega rounded rne | 16 (16) | +1.36e+00 | 2.5e-03 | 9.9e-03 | +1.37e+00 | +1.36e+00 | -0.8 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp16 shift=on omega int36 rne | 16 (16) | -1.71e-01 | 4.0e-03 | 1.6e-02 | -1.91e-01 | -4.11e-03 | -41.9 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp16 shift=on sigma rounded rne | 16 (16) | +1.35e+00 | 2.4e-03 | 9.4e-03 | +1.37e+00 | +1.36e+00 | -4.2 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp16 shift=on sigma int36 rne | 16 (16) | -1.69e-01 | 4.4e-03 | 1.8e-02 | -1.93e-01 | -2.57e-04 | -38.2 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | fp16 shift=off sigma int36 rne | 16 (16) | +5.74e-02 | 6.0e-02 | 2.4e-01 | +7.61e-03 | -2.57e-04 | +1.0 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | bf16 shift=on omega rounded rne | 16 (0) | +nan | nan | nan | +nan | -1.09e+01 | +nan |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | bf16 shift=on omega int36 rne | 16 (16) | -9.67e-01 | 7.7e-02 | 3.1e-01 | -9.30e-01 | +1.65e-02 | -12.7 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | bf16 shift=on sigma rounded rne | 16 (0) | +nan | nan | nan | +nan | -1.09e+01 | +nan |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | bf16 shift=on sigma int36 rne | 16 (16) | -7.95e-01 | 8.9e-02 | 3.6e-01 | -7.19e-01 | +1.03e-03 | -9.0 |
| sweep | shear | 32 | 1.9 | 0.01 | 3000 | bf16 shift=off sigma int36 rne | 16 (3) | +3.24e-01 | 8.8e-01 | 1.5e+00 | +2.15e+00 | +1.03e-03 | +0.4 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp32 shift=on omega rounded rne | 16 (16) | -2.72e-05 | 3.3e-08 | 1.3e-07 | -2.87e-05 | -2.05e-05 | -201.2 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp32 shift=on omega int36 rne | 16 (16) | -8.16e-06 | 3.8e-08 | 1.5e-07 | -7.91e-06 | +2.51e-07 | -221.7 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp32 shift=on sigma rounded rne | 16 (16) | -2.74e-05 | 3.5e-08 | 1.4e-07 | -2.89e-05 | -2.08e-05 | -191.0 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp32 shift=on sigma int36 rne | 16 (16) | -8.34e-06 | 5.4e-08 | 2.1e-07 | -8.07e-06 | +1.57e-08 | -155.6 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp16 shift=on omega rounded rne | 16 (16) | +6.75e-01 | 4.0e-04 | 1.6e-03 | +6.73e-01 | +6.78e-01 | -7.3 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp16 shift=on omega int36 rne | 16 (16) | -1.23e-02 | 3.2e-04 | 1.3e-03 | -1.65e-02 | -4.11e-03 | -25.6 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp16 shift=on sigma rounded rne | 16 (16) | +6.79e-01 | 2.5e-04 | 1.0e-03 | +6.77e-01 | +6.81e-01 | -9.8 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp16 shift=on sigma int36 rne | 16 (16) | -8.56e-03 | 4.0e-04 | 1.6e-03 | -1.21e-02 | -2.57e-04 | -20.6 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | fp16 shift=off sigma int36 rne | 16 (16) | -1.37e-01 | 5.6e-02 | 2.2e-01 | -5.19e-02 | -2.57e-04 | -2.4 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | bf16 shift=on omega rounded rne | 16 (0) | +nan | nan | nan | +nan | -5.42e+00 | +nan |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | bf16 shift=on omega int36 rne | 16 (16) | -1.64e-01 | 8.4e-03 | 3.3e-02 | -1.62e-01 | +1.65e-02 | -21.5 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | bf16 shift=on sigma rounded rne | 16 (0) | +nan | nan | nan | +nan | -5.44e+00 | +nan |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | bf16 shift=on sigma int36 rne | 16 (16) | -1.82e-01 | 6.2e-03 | 2.5e-02 | -1.72e-01 | +1.03e-03 | -29.4 |
| sweep | tgv | 32 | 1.9 | 0.01 | 1500 | bf16 shift=off sigma int36 rne | 16 (16) | -1.45e+00 | 8.9e-02 | 3.6e-01 | -4.90e-01 | +1.03e-03 | -16.3 |
| sweep | shear | 16 | 1.99 | 0.01 | 8000 | fp32 shift=on omega int36 rne | 16 (16) | -1.30e-05 | 7.2e-07 | 2.9e-06 | -9.74e-06 | -9.58e-07 | -16.7 |
| sweep | shear | 16 | 1.99 | 0.01 | 8000 | fp32 shift=on sigma int36 rne | 16 (16) | -1.05e-05 | 8.8e-07 | 3.5e-06 | -7.92e-06 | -2.24e-08 | -11.9 |
| sweep | shear | 16 | 1.99 | 0.01 | 8000 | fp16 shift=on omega int36 rne | 64 (64) | -1.41e-01 | 4.5e-02 | 3.6e-01 | -7.39e-02 | -2.36e-02 | -2.6 |
| sweep | shear | 16 | 1.99 | 0.01 | 8000 | fp16 shift=on sigma int36 rne | 64 (64) | -6.03e-02 | 3.3e-02 | 2.6e-01 | -5.39e-02 | +2.15e-04 | -1.8 |
| sweep | shear | 16 | 1.99 | 0.01 | 8000 | bf16 shift=on omega int36 rne | 64 (63) | -9.11e-01 | 3.9e-02 | 3.1e-01 | -9.20e-01 | -2.20e-01 | -17.5 |
| sweep | shear | 16 | 1.99 | 0.01 | 8000 | bf16 shift=on sigma int36 rne | 64 (63) | -8.88e-01 | 3.0e-02 | 2.4e-01 | -9.27e-01 | +9.81e-04 | -29.3 |
| dense full | shear | 32 | 1.5 | 0.01 | 467 | fp16 shift=on omega int36 rne | 16 (16) | +7.95e-03 | 7.8e-04 | 3.1e-03 | +6.16e-03 | +0.00e+00 | +10.2 |
| dense state | shear | 32 | 1.5 | 0.01 | 467 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | -2.41e-04 | 1.6e-04 | 6.4e-04 | -3.55e-04 | +0.00e+00 | -1.5 |
| dense full | shear | 32 | 1.5 | 0.01 | 467 | fp16 shift=on sigma int36 rne | 16 (16) | +5.09e-03 | 9.1e-04 | 3.6e-03 | +2.97e-03 | +0.00e+00 | +5.6 |
| dense state | shear | 32 | 1.5 | 0.01 | 467 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | -1.35e-04 | 1.4e-04 | 5.6e-04 | -5.21e-04 | +0.00e+00 | -1.0 |
| dense full | shear | 32 | 1.5 | 0.01 | 467 | bf16 shift=on omega int36 rne | 16 (16) | -7.64e-01 | 2.3e-02 | 9.2e-02 | -7.34e-01 | +0.00e+00 | -33.3 |
| dense state | shear | 32 | 1.5 | 0.01 | 467 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +6.73e-04 | 1.8e-03 | 7.3e-03 | +1.21e-02 | +0.00e+00 | +0.4 |
| dense full | shear | 32 | 1.5 | 0.01 | 467 | bf16 shift=on sigma int36 rne | 16 (16) | -7.82e-01 | 2.3e-02 | 9.1e-02 | -7.79e-01 | +0.00e+00 | -34.4 |
| dense state | shear | 32 | 1.5 | 0.01 | 467 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +9.87e-04 | 2.3e-03 | 9.3e-03 | +1.17e-02 | +0.00e+00 | +0.4 |
| dense full | shear | 32 | 1.7 | 0.01 | 882 | fp16 shift=on omega int36 rne | 16 (16) | -2.60e-02 | 1.5e-03 | 6.1e-03 | -3.54e-02 | -7.66e-04 | -16.5 |
| dense state | shear | 32 | 1.7 | 0.01 | 882 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +9.61e-06 | 2.0e-04 | 8.1e-04 | -1.43e-04 | +0.00e+00 | +0.0 |
| dense full | shear | 32 | 1.7 | 0.01 | 882 | fp16 shift=on sigma int36 rne | 16 (16) | -2.45e-02 | 1.8e-03 | 7.3e-03 | -3.61e-02 | +1.91e-04 | -13.5 |
| dense state | shear | 32 | 1.7 | 0.01 | 882 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +8.26e-05 | 2.1e-04 | 8.4e-04 | -5.64e-04 | +0.00e+00 | +0.4 |
| dense full | shear | 32 | 1.7 | 0.01 | 882 | bf16 shift=on omega int36 rne | 16 (16) | -8.12e-01 | 1.8e-02 | 7.3e-02 | -7.90e-01 | -1.22e-02 | -43.7 |
| dense state | shear | 32 | 1.7 | 0.01 | 882 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | -6.47e-03 | 2.1e-03 | 8.2e-03 | -3.40e-03 | +0.00e+00 | -3.2 |
| dense full | shear | 32 | 1.7 | 0.01 | 882 | bf16 shift=on sigma int36 rne | 16 (16) | -8.12e-01 | 1.5e-02 | 5.8e-02 | -8.15e-01 | +3.06e-03 | -56.0 |
| dense state | shear | 32 | 1.7 | 0.01 | 882 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | -7.96e-03 | 2.7e-03 | 1.1e-02 | -6.97e-03 | +0.00e+00 | -3.0 |
| dense full | shear | 32 | 1.8 | 0.01 | 1401 | fp16 shift=on omega int36 rne | 16 (16) | -4.42e-02 | 3.2e-03 | 1.3e-02 | -6.60e-02 | +1.09e-03 | -14.3 |
| dense state | shear | 32 | 1.8 | 0.01 | 1401 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +1.26e-03 | 2.0e-04 | 8.1e-04 | +2.10e-04 | +0.00e+00 | +6.3 |
| dense full | shear | 32 | 1.8 | 0.01 | 1401 | fp16 shift=on sigma int36 rne | 16 (16) | -4.42e-02 | 2.0e-03 | 8.1e-03 | -7.14e-02 | -2.71e-04 | -21.7 |
| dense state | shear | 32 | 1.8 | 0.01 | 1401 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +1.28e-03 | 2.7e-04 | 1.1e-03 | +1.48e-04 | +0.00e+00 | +4.7 |
| dense full | shear | 32 | 1.8 | 0.01 | 1401 | bf16 shift=on omega int36 rne | 16 (16) | -7.82e-01 | 2.2e-02 | 8.8e-02 | -7.74e-01 | +1.74e-02 | -36.2 |
| dense state | shear | 32 | 1.8 | 0.01 | 1401 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | -4.47e-02 | 3.4e-03 | 1.4e-02 | -3.28e-02 | +0.00e+00 | -13.2 |
| dense full | shear | 32 | 1.8 | 0.01 | 1401 | bf16 shift=on sigma int36 rne | 16 (16) | -7.93e-01 | 2.6e-02 | 1.0e-01 | -7.93e-01 | +1.09e-03 | -30.3 |
| dense state | shear | 32 | 1.8 | 0.01 | 1401 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | -4.67e-02 | 4.1e-03 | 1.7e-02 | -3.54e-02 | +0.00e+00 | -11.3 |
| dense full | shear | 32 | 1.9 | 0.01 | 2957 | fp16 shift=on omega int36 rne | 16 (16) | -1.69e-01 | 3.9e-03 | 1.5e-02 | -1.88e-01 | -4.11e-03 | -42.9 |
| dense state | shear | 32 | 1.9 | 0.01 | 2957 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +6.41e-04 | 2.5e-04 | 9.9e-04 | +3.36e-04 | +0.00e+00 | +2.6 |
| dense full | shear | 32 | 1.9 | 0.01 | 2957 | fp16 shift=on sigma int36 rne | 16 (16) | -1.67e-01 | 3.3e-03 | 1.3e-02 | -1.97e-01 | -2.57e-04 | -49.8 |
| dense state | shear | 32 | 1.9 | 0.01 | 2957 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +7.07e-04 | 4.7e-04 | 1.9e-03 | +1.75e-04 | +0.00e+00 | +1.5 |
| dense full | shear | 32 | 1.9 | 0.01 | 2957 | bf16 shift=on omega int36 rne | 16 (16) | -9.23e-01 | 8.6e-02 | 3.4e-01 | -9.06e-01 | +1.65e-02 | -11.0 |
| dense state | shear | 32 | 1.9 | 0.01 | 2957 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | -2.20e-02 | 4.7e-03 | 1.9e-02 | -1.66e-02 | +0.00e+00 | -4.6 |
| dense full | shear | 32 | 1.9 | 0.01 | 2957 | bf16 shift=on sigma int36 rne | 16 (16) | -8.05e-01 | 9.7e-02 | 3.9e-01 | -6.80e-01 | +1.03e-03 | -8.3 |
| dense state | shear | 32 | 1.9 | 0.01 | 2957 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | -3.90e-02 | 1.3e-02 | 5.0e-02 | -3.66e-02 | +0.00e+00 | -3.1 |
| dense full | shear | 32 | 1.95 | 0.01 | 6070 | fp16 shift=on omega int36 rne | 16 (16) | -4.53e-01 | 6.4e-02 | 2.5e-01 | -3.74e-01 | -4.01e-03 | -7.1 |
| dense state | shear | 32 | 1.95 | 0.01 | 6070 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +1.17e-04 | 5.3e-04 | 2.1e-03 | -3.83e-04 | +0.00e+00 | +0.2 |
| dense full | shear | 32 | 1.95 | 0.01 | 6070 | fp16 shift=on sigma int36 rne | 16 (16) | -5.14e-01 | 6.3e-02 | 2.5e-01 | -4.63e-01 | -2.50e-04 | -8.2 |
| dense state | shear | 32 | 1.95 | 0.01 | 6070 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +8.35e-04 | 5.6e-04 | 2.2e-03 | +7.57e-04 | +0.00e+00 | +1.5 |
| dense full | shear | 32 | 1.95 | 0.01 | 6070 | bf16 shift=on omega int36 rne | 16 (16) | -1.04e+00 | 4.2e-02 | 1.7e-01 | -1.05e+00 | -6.40e-02 | -23.1 |
| dense state | shear | 32 | 1.95 | 0.01 | 6070 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +1.41e-02 | 4.5e-03 | 1.8e-02 | +1.69e-02 | +0.00e+00 | +3.2 |
| dense full | shear | 32 | 1.95 | 0.01 | 6070 | bf16 shift=on sigma int36 rne | 16 (16) | -1.07e+00 | 1.3e-02 | 5.2e-02 | -1.17e+00 | +1.00e-03 | -82.6 |
| dense state | shear | 32 | 1.95 | 0.01 | 6070 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +1.07e-02 | 4.3e-03 | 1.7e-02 | +9.46e-03 | +0.00e+00 | +2.5 |
| dense full | shear | 32 | 1.98 | 0.01 | 15408 | fp16 shift=on omega int36 rne | 16 (16) | -1.50e-01 | 1.5e-01 | 5.9e-01 | -6.52e-01 | -2.37e-02 | -0.9 |
| dense state | shear | 32 | 1.98 | 0.01 | 15408 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | -9.62e-05 | 7.5e-04 | 3.0e-03 | -3.57e-05 | +0.00e+00 | -0.1 |
| dense full | shear | 32 | 1.98 | 0.01 | 15408 | fp16 shift=on sigma int36 rne | 16 (16) | +1.39e-02 | 1.5e-01 | 6.2e-01 | -1.62e-01 | +2.16e-04 | +0.1 |
| dense state | shear | 32 | 1.98 | 0.01 | 15408 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +7.52e-04 | 9.4e-04 | 3.8e-03 | +2.51e-04 | +0.00e+00 | +0.8 |
| dense full | shear | 32 | 1.98 | 0.01 | 15408 | bf16 shift=on omega int36 rne | 16 (16) | -1.06e+00 | 1.1e-02 | 4.2e-02 | -1.03e+00 | +1.74e-01 | -116.5 |
| dense state | shear | 32 | 1.98 | 0.01 | 15408 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +4.08e-02 | 5.5e-03 | 2.2e-02 | +3.08e-02 | +0.00e+00 | +7.4 |
| dense full | shear | 32 | 1.98 | 0.01 | 15408 | bf16 shift=on sigma int36 rne | 16 (16) | -1.06e+00 | 1.0e-02 | 4.0e-02 | -1.03e+00 | +9.86e-04 | -106.1 |
| dense state | shear | 32 | 1.98 | 0.01 | 15408 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +5.35e-02 | 6.8e-03 | 2.7e-02 | +4.61e-02 | +0.00e+00 | +7.9 |
| dense full | shear | 32 | 1.99 | 0.01 | 30971 | fp16 shift=on omega int36 rne | 16 (16) | -2.91e-01 | 2.9e-01 | 1.2e+00 | -5.53e-01 | -2.36e-02 | -0.9 |
| dense state | shear | 32 | 1.99 | 0.01 | 30971 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +2.08e-03 | 5.6e-04 | 2.2e-03 | +1.50e-03 | +0.00e+00 | +3.7 |
| dense full | shear | 32 | 1.99 | 0.01 | 30971 | fp16 shift=on sigma int36 rne | 16 (16) | +4.25e-01 | 3.3e-01 | 1.3e+00 | -7.22e-02 | +2.15e-04 | +1.3 |
| dense state | shear | 32 | 1.99 | 0.01 | 30971 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +1.22e-03 | 1.2e-03 | 4.7e-03 | +1.33e-03 | +0.00e+00 | +1.0 |
| dense full | shear | 32 | 1.99 | 0.01 | 30971 | bf16 shift=on omega int36 rne | 16 (16) | -9.22e-01 | 7.5e-02 | 3.0e-01 | -9.20e-01 | -2.20e-01 | -9.3 |
| dense state | shear | 32 | 1.99 | 0.01 | 30971 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +8.31e-02 | 1.1e-02 | 4.3e-02 | +6.52e-02 | +0.00e+00 | +7.7 |
| dense full | shear | 32 | 1.99 | 0.01 | 30971 | bf16 shift=on sigma int36 rne | 16 (16) | -9.88e-01 | 2.8e-02 | 1.1e-01 | -1.01e+00 | +9.81e-04 | -35.8 |
| dense state | shear | 32 | 1.99 | 0.01 | 30971 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +9.51e-02 | 1.1e-02 | 4.3e-02 | +8.76e-02 | +0.00e+00 | +8.8 |
| dense full | shear | 32 | 1.995 | 0.01 | 62097 | fp16 shift=on omega int36 rne | 16 (16) | -5.31e-01 | 1.5e-01 | 5.9e-01 | -7.34e-01 | -2.35e-02 | -3.5 |
| dense state | shear | 32 | 1.995 | 0.01 | 62097 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +3.98e-03 | 2.1e-03 | 8.4e-03 | +2.83e-03 | +0.00e+00 | +1.9 |
| dense full | shear | 32 | 1.995 | 0.01 | 62097 | fp16 shift=on sigma int36 rne | 16 (15) | -4.35e-01 | 1.5e-01 | 6.0e-01 | -5.01e-01 | +2.14e-04 | -2.8 |
| dense state | shear | 32 | 1.995 | 0.01 | 62097 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +6.61e-03 | 2.3e-03 | 9.4e-03 | +7.69e-03 | +0.00e+00 | +2.8 |
| dense full | shear | 32 | 1.995 | 0.01 | 62097 | bf16 shift=on omega int36 rne | 16 (16) | -1.05e+00 | 1.0e-02 | 4.1e-02 | -1.03e+00 | +5.65e-01 | -155.8 |
| dense state | shear | 32 | 1.995 | 0.01 | 62097 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +2.34e-01 | 4.1e-02 | 1.6e-01 | +2.29e-01 | +0.00e+00 | +5.8 |
| dense full | shear | 32 | 1.995 | 0.01 | 62097 | bf16 shift=on sigma int36 rne | 16 (16) | -9.80e-01 | 4.3e-02 | 1.7e-01 | -1.03e+00 | +9.79e-04 | -22.9 |
| dense state | shear | 32 | 1.995 | 0.01 | 62097 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +2.12e-01 | 4.2e-02 | 1.7e-01 | +2.21e-01 | +0.00e+00 | +5.0 |
| dense full | shear | 16 | 1.99 | 0.01 | 7743 | fp16 shift=on omega int36 rne | 16 (16) | -2.87e-01 | 1.2e-01 | 4.8e-01 | -3.66e-01 | -2.36e-02 | -2.2 |
| dense state | shear | 16 | 1.99 | 0.01 | 7743 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +1.12e-03 | 5.0e-04 | 2.0e-03 | +5.12e-04 | +0.00e+00 | +2.2 |
| dense full | shear | 16 | 1.99 | 0.01 | 7743 | fp16 shift=on sigma int36 rne | 16 (16) | -6.57e-02 | 4.7e-02 | 1.9e-01 | +6.96e-02 | +2.15e-04 | -1.4 |
| dense state | shear | 16 | 1.99 | 0.01 | 7743 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +8.17e-04 | 6.6e-04 | 2.6e-03 | +1.31e-03 | +0.00e+00 | +1.2 |
| dense full | shear | 16 | 1.99 | 0.01 | 7743 | bf16 shift=on omega int36 rne | 16 (16) | -8.50e-01 | 6.4e-02 | 2.6e-01 | -8.70e-01 | -2.20e-01 | -9.8 |
| dense state | shear | 16 | 1.99 | 0.01 | 7743 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +2.40e-02 | 7.7e-03 | 3.1e-02 | +2.03e-02 | +0.00e+00 | +3.1 |
| dense full | shear | 16 | 1.99 | 0.01 | 7743 | bf16 shift=on sigma int36 rne | 16 (16) | -9.17e-01 | 7.9e-02 | 3.1e-01 | -8.79e-01 | +9.81e-04 | -11.7 |
| dense state | shear | 16 | 1.99 | 0.01 | 7743 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +2.30e-02 | 4.8e-03 | 1.9e-02 | +2.40e-02 | +0.00e+00 | +4.7 |
| dense full | shear | 64 | 1.99 | 0.01 | 123881 | fp16 shift=on omega int36 rne | 16 (12) | +1.59e-04 | 5.1e-01 | 1.8e+00 | -7.75e-01 | -2.36e-02 | +0.0 |
| dense state | shear | 64 | 1.99 | 0.01 | 123881 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +5.61e-03 | 1.3e-03 | 5.2e-03 | +7.05e-03 | +0.00e+00 | +4.3 |
| dense full | shear | 64 | 1.99 | 0.01 | 123881 | fp16 shift=on sigma int36 rne | 16 (11) | -6.76e-01 | 7.5e-01 | 2.5e+00 | -9.19e-01 | +2.15e-04 | -0.9 |
| dense state | shear | 64 | 1.99 | 0.01 | 123881 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +7.57e-03 | 1.4e-03 | 5.6e-03 | +5.32e-03 | +0.00e+00 | +5.4 |
| dense full | shear | 64 | 1.99 | 0.01 | 123881 | bf16 shift=on omega int36 rne | 16 (16) | -6.59e-01 | 2.3e-01 | 9.1e-01 | -5.96e-01 | -2.20e-01 | -1.9 |
| dense state | shear | 64 | 1.99 | 0.01 | 123881 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +3.30e-01 | 3.8e-02 | 1.5e-01 | +3.14e-01 | +0.00e+00 | +8.7 |
| dense full | shear | 64 | 1.99 | 0.01 | 123881 | bf16 shift=on sigma int36 rne | 16 (15) | -1.13e-01 | 4.9e-01 | 1.9e+00 | -1.04e-02 | +9.81e-04 | -0.2 |
| dense state | shear | 64 | 1.99 | 0.01 | 123881 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +2.70e-01 | 2.5e-02 | 1.0e-01 | +2.06e-01 | +0.00e+00 | +10.7 |
| dense full | shear | 32 | 1.99 | 0.005 | 30971 | fp16 shift=on omega int36 rne | 16 (16) | -1.63e+00 | 3.6e-01 | 1.4e+00 | -7.71e-01 | -2.36e-02 | -4.5 |
| dense state | shear | 32 | 1.99 | 0.005 | 30971 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +2.61e-03 | 1.5e-03 | 5.9e-03 | +1.73e-03 | +0.00e+00 | +1.8 |
| dense full | shear | 32 | 1.99 | 0.005 | 30971 | fp16 shift=on sigma int36 rne | 16 (16) | -1.66e+00 | 3.8e-01 | 1.5e+00 | +5.92e-02 | +2.15e-04 | -4.4 |
| dense state | shear | 32 | 1.99 | 0.005 | 30971 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | -4.17e-04 | 8.3e-04 | 3.3e-03 | -1.63e-03 | +0.00e+00 | -0.5 |
| dense full | shear | 32 | 1.99 | 0.005 | 30971 | bf16 shift=on omega int36 rne | 16 (13) | -5.67e-01 | 2.0e-01 | 7.3e-01 | -7.77e-01 | -2.20e-01 | -1.7 |
| dense state | shear | 32 | 1.99 | 0.005 | 30971 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +7.45e-02 | 6.9e-03 | 2.7e-02 | +5.02e-02 | +0.00e+00 | +10.8 |
| dense full | shear | 32 | 1.99 | 0.005 | 30971 | bf16 shift=on sigma int36 rne | 16 (11) | -6.47e-01 | 1.5e-01 | 5.0e-01 | -6.81e-01 | +9.81e-04 | -4.3 |
| dense state | shear | 32 | 1.99 | 0.005 | 30971 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +7.90e-02 | 7.4e-03 | 2.9e-02 | +5.75e-02 | +0.00e+00 | +10.7 |
| dense full | shear | 32 | 1.99 | 0.02 | 30971 | fp16 shift=on omega int36 rne | 16 (16) | -9.72e-01 | 1.9e-01 | 7.7e-01 | -1.19e+00 | -2.36e-02 | -4.9 |
| dense state | shear | 32 | 1.99 | 0.02 | 30971 | fp64 shift=on omega int36 rne store=fp16/rne | 16 (16) | +1.61e-03 | 1.4e-03 | 5.6e-03 | +2.69e-03 | +0.00e+00 | +1.2 |
| dense full | shear | 32 | 1.99 | 0.02 | 30971 | fp16 shift=on sigma int36 rne | 16 (16) | -5.16e-01 | 2.2e-01 | 8.6e-01 | -9.37e-01 | +2.15e-04 | -2.4 |
| dense state | shear | 32 | 1.99 | 0.02 | 30971 | fp64 shift=on sigma int36 rne store=fp16/rne | 16 (16) | +2.71e-03 | 9.1e-04 | 3.6e-03 | +2.37e-03 | +0.00e+00 | +3.0 |
| dense full | shear | 32 | 1.99 | 0.02 | 30971 | bf16 shift=on omega int36 rne | 16 (16) | -1.86e-01 | 1.6e-01 | 6.4e-01 | -6.05e-01 | -2.20e-01 | +0.2 |
| dense state | shear | 32 | 1.99 | 0.02 | 30971 | fp64 shift=on omega int36 rne store=bf16/rne | 16 (16) | +1.25e-01 | 1.8e-02 | 7.3e-02 | +1.18e-01 | +0.00e+00 | +6.8 |
| dense full | shear | 32 | 1.99 | 0.02 | 30971 | bf16 shift=on sigma int36 rne | 16 (14) | +4.08e-01 | 4.3e-01 | 1.6e+00 | +6.76e-01 | +9.81e-04 | +1.0 |
| dense state | shear | 32 | 1.99 | 0.02 | 30971 | fp64 shift=on sigma int36 rne store=bf16/rne | 16 (16) | +1.19e-01 | 2.2e-02 | 8.7e-02 | +1.40e-01 | +0.00e+00 | +5.5 |
| hardware | shear | 32 | 1.9 | 0.01 | 3000 | fp16 shift=on sigma int36 rne accum=fp32 | 16 (16) | -8.88e-01 | 2.5e-02 | 1.0e-01 | -9.15e-01 | -2.57e-04 | -35.3 |
| hardware | shear | 32 | 1.9 | 0.01 | 3000 | bf16 shift=on sigma int36 rne accum=fp32 | 16 (16) | -1.02e+00 | 3.6e-03 | 1.5e-02 | -1.01e+00 | +1.03e-03 | -281.4 |
| hardware | shear | 16 | 1.99 | 0.01 | 8000 | fp16 shift=on sigma int36 rne accum=fp32 | 64 (64) | -6.26e-01 | 3.2e-02 | 2.6e-01 | -6.90e-01 | +2.15e-04 | -19.3 |
| hardware | shear | 16 | 1.99 | 0.01 | 8000 | bf16 shift=on sigma int36 rne accum=fp32 | 64 (64) | -1.01e+00 | 4.7e-03 | 3.7e-02 | -1.01e+00 | +9.81e-04 | -216.2 |
