# z-scores against the coefficient prediction

z = (measured - predicted) / s.e.; 95 % interval with Student t (k - 1 dof).  chi^2 over rows with independent replicas only, SR and RNE separately (RNE: dithered replicas of `replicas` and `ceiling`; the original RNE replicas are deterministic phase shifts, not iid).  For a sigma row the 95 % upper bound of |bias| is max(|lo|, |hi|).

## Summary

| table | SR rows | chi^2 | p | max abs z | iid RNE rows | chi^2 | p | max abs z |
|---|---|---|---|---|---|---|---|---|
| sweep: shear N=32 omega=1.9 | 12 | 9.1 | 0.7 | 1.7 | 0 | 0.0 | nan | nan |
| sweep: tgv N=32 omega=1.9 | 12 | 30.5 | 0.0023 | 3.1 | 0 | 0.0 | nan | nan |
| sweep: shear N=16 omega=1.99 | 6 | 54.3 | 6.4e-10 | 5.4 | 0 | 0.0 | nan | nan |
| storage: shear N=32 omega=1.9 | 6 | 5.7 | 0.45 | 2.0 | 0 | 0.0 | nan | nan |
| storage: tgv N=32 omega=1.9 | 6 | 4.6 | 0.6 | 1.3 | 0 | 0.0 | nan | nan |
| storage: shear N=16 omega=1.99 | 5 | 64.8 | 1.2e-12 | 8.0 | 0 | 0.0 | nan | nan |
| followup B | 4 | 75.3 | 1.7e-15 | 7.7 | 0 | 0.0 | nan | nan |
| followup C | 0 | 0.0 | nan | nan | 0 | 0.0 | nan | nan |
| dense full | 42 | 133.6 | 1.7e-11 | 3.9 | 0 | 0.0 | nan | nan |
| dense state | 48 | 144.7 | 1.3e-11 | 4.5 | 0 | 0.0 | nan | nan |
| dense coef | 0 | 0.0 | nan | nan | 0 | 0.0 | nan | nan |
| poiseuille M (uc) | 53 | 52.1 | 0.51 | 2.2 | 0 | 0.0 | nan | nan |
| poiseuille U (uc) | 21 | 22.7 | 0.36 | 3.1 | 0 | 0.0 | nan | nan |
| replicas sweep: shear N=32 omega=1.9 | 0 | 0.0 | nan | nan | 12 | 5338.2 | 0 | 41.9 |
| replicas sweep: tgv N=32 omega=1.9 | 0 | 0.0 | nan | nan | 12 | 153157.8 | 0 | 221.7 |
| replicas sweep: shear N=16 omega=1.99 | 0 | 0.0 | nan | nan | 6 | 1594.4 | 0 | 29.3 |
| replicas dense full | 0 | 0.0 | nan | nan | 48 | 74179.9 | 0 | 155.8 |
| replicas dense state | 0 | 0.0 | nan | nan | 48 | 1382.3 | 5.5e-258 | 13.2 |
| replicas hardware: shear N=32 omega=1.9 | 0 | 0.0 | nan | nan | 2 | 80419.1 | 0 | 281.4 |
| replicas hardware: shear N=16 omega=1.99 | 0 | 0.0 | nan | nan | 2 | 47136.7 | 0 | 216.2 |
| ceiling M (q) RNE rest | 0 | 0.0 | nan | nan | 50 | 23848024541398.1 | 0 | 4602127.8 |
| ceiling M (q) RNE exact | 0 | 0.0 | nan | nan | 51 | 174543236.9 | 0 | 10254.0 |
| ceiling M (q) SR exact | 33 | 248.9 | 5.7e-35 | 11.8 | 0 | 0.0 | nan | nan |
| ceiling M (q) SR rest | 23 | 31.4 | 0.11 | 3.1 | 0 | 0.0 | nan | nan |

## sweep: shear N=32 omega=1.9

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| fp32 shift=on omega rounded rne | RNE | 4 | -5.20e-05 | 6.0e-07 | [-5.39e-05, -5.01e-05] | -4.13e-05 | -17.9 |
| fp32 shift=on omega int36 rne | RNE | 4 | +1.73e-07 | 6.3e-07 | [-1.82e-06, +2.17e-06] | +2.51e-07 | -0.1 |
| fp32 shift=on sigma rounded rne | RNE | 4 | -5.27e-05 | 8.1e-07 | [-5.53e-05, -5.02e-05] | -4.16e-05 | -13.7 |
| fp32 shift=on sigma int36 rne | RNE | 4 | +1.67e-06 | 5.7e-07 | [-1.33e-07, +3.48e-06] | +1.57e-08 | +2.9 |
| fp32 shift=on omega rounded sr | SR | 16 | -4.14e-05 | 9.0e-08 | [-4.16e-05, -4.12e-05] | -4.13e-05 | -0.9 |
| fp32 shift=on omega int36 sr | SR | 16 | +2.78e-07 | 8.6e-08 | [+9.34e-08, +4.62e-07] | +2.51e-07 | +0.3 |
| fp32 shift=on sigma rounded sr | SR | 16 | -4.16e-05 | 8.4e-08 | [-4.18e-05, -4.14e-05] | -4.16e-05 | +0.0 |
| fp32 shift=on sigma int36 sr | SR | 16 | +8.95e-08 | 8.5e-08 | [-9.09e-08, +2.70e-07] | +1.57e-08 | +0.9 |
| fp16 shift=on omega rounded rne | RNE | 4 | +1.36e+00 | 5.1e-03 | [+1.34e+00, +1.37e+00] | +1.36e+00 | -0.4 |
| fp16 shift=on omega int36 rne | RNE | 4 | -1.51e-01 | 7.8e-03 | [-1.76e-01, -1.27e-01] | -4.11e-03 | -19.0 |
| fp16 shift=on sigma rounded rne | RNE | 4 | +1.36e+00 | 1.9e-03 | [+1.35e+00, +1.37e+00] | +1.36e+00 | -1.1 |
| fp16 shift=on sigma int36 rne | RNE | 4 | -1.66e-01 | 6.8e-03 | [-1.88e-01, -1.45e-01] | -2.57e-04 | -24.5 |
| fp16 shift=on omega rounded sr | SR | 16 | +1.36e+00 | 8.8e-04 | [+1.36e+00, +1.36e+00] | +1.36e+00 | -0.7 |
| fp16 shift=on omega int36 sr | SR | 16 | -4.17e-03 | 7.0e-04 | [-5.65e-03, -2.68e-03] | -4.11e-03 | -0.1 |
| fp16 shift=on sigma rounded sr | SR | 16 | +1.36e+00 | 6.6e-04 | [+1.36e+00, +1.36e+00] | +1.36e+00 | +0.7 |
| fp16 shift=on sigma int36 sr | SR | 16 | +5.65e-04 | 8.2e-04 | [-1.19e-03, +2.32e-03] | -2.57e-04 | +1.0 |
| bf16 shift=on omega rounded rne | RNE | 4 | nan | nan | - | -1.09e+01 | +nan |
| bf16 shift=on omega int36 rne | RNE | 4 | -7.60e-01 | 2.1e-01 | [-1.44e+00, -7.87e-02] | +1.65e-02 | -3.6 |
| bf16 shift=on sigma rounded rne | RNE | 4 | nan | nan | - | -1.09e+01 | +nan |
| bf16 shift=on sigma int36 rne | RNE | 4 | -9.36e-01 | 1.4e-01 | [-1.37e+00, -4.99e-01] | +1.03e-03 | -6.8 |
| bf16 shift=on omega rounded sr | SR | 16 | nan | nan | - | -1.09e+01 | +nan |
| bf16 shift=on omega int36 sr | SR | 16 | +1.17e-02 | 5.2e-03 | [+6.64e-04, +2.27e-02] | +1.65e-02 | -0.9 |
| bf16 shift=on sigma rounded sr | SR | 16 | nan | nan | - | -1.09e+01 | +nan |
| bf16 shift=on sigma int36 sr | SR | 16 | +7.42e-04 | 4.9e-03 | [-9.75e-03, +1.12e-02] | +1.03e-03 | -0.1 |
| fp16 shift=off sigma int36 rne | RNE | 4 | +1.04e-01 | 1.6e-01 | [-3.93e-01, +6.01e-01] | -2.57e-04 | +0.7 |
| fp16 shift=off sigma int36 sr | SR | 16 | +2.20e-02 | 1.3e-02 | [-5.97e-03, +5.00e-02] | -2.57e-04 | +1.7 |
| bf16 shift=off sigma int36 rne | RNE | 4 | nan | nan | - | +1.03e-03 | +nan |
| bf16 shift=off sigma int36 sr | SR | 16 | +1.94e-01 | 1.5e-01 | [-1.25e-01, +5.13e-01] | +1.03e-03 | +1.3 |

## sweep: tgv N=32 omega=1.9

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| fp32 shift=on omega rounded rne | RNE | 4 | -2.73e-05 | 3.0e-07 | [-2.82e-05, -2.64e-05] | -2.05e-05 | -22.9 |
| fp32 shift=on omega int36 rne | RNE | 4 | -5.45e-06 | 1.6e-06 | [-1.06e-05, -2.55e-07] | +2.51e-07 | -3.5 |
| fp32 shift=on sigma rounded rne | RNE | 4 | -2.76e-05 | 4.0e-07 | [-2.88e-05, -2.63e-05] | -2.08e-05 | -17.2 |
| fp32 shift=on sigma int36 rne | RNE | 4 | -5.79e-06 | 1.7e-06 | [-1.11e-05, -5.19e-07] | +1.57e-08 | -3.5 |
| fp32 shift=on omega rounded sr | SR | 16 | -2.04e-05 | 5.3e-08 | [-2.05e-05, -2.03e-05] | -2.05e-05 | +2.1 |
| fp32 shift=on omega int36 sr | SR | 16 | +2.88e-07 | 6.8e-08 | [+1.43e-07, +4.34e-07] | +2.51e-07 | +0.5 |
| fp32 shift=on sigma rounded sr | SR | 16 | -2.09e-05 | 7.0e-08 | [-2.10e-05, -2.07e-05] | -2.08e-05 | -1.3 |
| fp32 shift=on sigma int36 sr | SR | 16 | +1.08e-07 | 7.3e-08 | [-4.76e-08, +2.64e-07] | +1.57e-08 | +1.3 |
| fp16 shift=on omega rounded rne | RNE | 4 | +6.74e-01 | 4.9e-04 | [+6.73e-01, +6.76e-01] | +6.78e-01 | -6.4 |
| fp16 shift=on omega int36 rne | RNE | 4 | -1.09e-02 | 2.0e-03 | [-1.74e-02, -4.41e-03] | -4.11e-03 | -3.3 |
| fp16 shift=on sigma rounded rne | RNE | 4 | +6.78e-01 | 8.6e-04 | [+6.76e-01, +6.81e-01] | +6.81e-01 | -3.5 |
| fp16 shift=on sigma int36 rne | RNE | 4 | -7.20e-03 | 1.6e-03 | [-1.24e-02, -1.97e-03] | -2.57e-04 | -4.2 |
| fp16 shift=on omega rounded sr | SR | 16 | +6.79e-01 | 4.3e-04 | [+6.78e-01, +6.80e-01] | +6.78e-01 | +3.1 |
| fp16 shift=on omega int36 sr | SR | 16 | -3.96e-03 | 4.8e-04 | [-4.98e-03, -2.93e-03] | -4.11e-03 | +0.3 |
| fp16 shift=on sigma rounded sr | SR | 16 | +6.82e-01 | 4.9e-04 | [+6.81e-01, +6.83e-01] | +6.81e-01 | +0.8 |
| fp16 shift=on sigma int36 sr | SR | 16 | +1.89e-04 | 4.2e-04 | [-7.09e-04, +1.09e-03] | -2.57e-04 | +1.1 |
| bf16 shift=on omega rounded rne | RNE | 4 | nan | nan | - | -5.42e+00 | +nan |
| bf16 shift=on omega int36 rne | RNE | 4 | -2.01e-01 | 2.0e-02 | [-2.64e-01, -1.38e-01] | +1.65e-02 | -11.0 |
| bf16 shift=on sigma rounded rne | RNE | 4 | nan | nan | - | -5.44e+00 | +nan |
| bf16 shift=on sigma int36 rne | RNE | 4 | -2.23e-01 | 1.2e-02 | [-2.62e-01, -1.83e-01] | +1.03e-03 | -17.9 |
| bf16 shift=on omega rounded sr | SR | 16 | nan | nan | - | -5.42e+00 | +nan |
| bf16 shift=on omega int36 sr | SR | 16 | +1.55e-02 | 4.7e-03 | [+5.44e-03, +2.56e-02] | +1.65e-02 | -0.2 |
| bf16 shift=on sigma rounded sr | SR | 16 | nan | nan | - | -5.44e+00 | +nan |
| bf16 shift=on sigma int36 sr | SR | 16 | +3.38e-03 | 4.2e-03 | [-5.48e-03, +1.22e-02] | +1.03e-03 | +0.6 |
| fp16 shift=off sigma int36 rne | RNE | 4 | -7.63e-01 | 9.0e-02 | [-1.05e+00, -4.76e-01] | -2.57e-04 | -8.5 |
| fp16 shift=off sigma int36 sr | SR | 16 | +7.55e-03 | 6.1e-03 | [-5.44e-03, +2.05e-02] | -2.57e-04 | +1.3 |
| bf16 shift=off sigma int36 rne | RNE | 4 | -1.22e+00 | 2.9e-01 | [-2.14e+00, -3.01e-01] | +1.03e-03 | -4.2 |
| bf16 shift=off sigma int36 sr | SR | 16 | +3.76e-01 | 1.3e-01 | [+1.06e-01, +6.46e-01] | +1.03e-03 | +3.0 |

## sweep: shear N=16 omega=1.99

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| fp32 shift=on omega int36 rne | RNE | 4 | -1.03e-05 | 2.3e-06 | [-1.75e-05, -3.12e-06] | -9.58e-07 | -4.1 |
| fp32 shift=on sigma int36 rne | RNE | 4 | -6.74e-06 | 1.8e-06 | [-1.26e-05, -8.77e-07] | -2.24e-08 | -3.6 |
| fp32 shift=on omega int36 sr | SR | 16 | -1.28e-06 | 2.6e-07 | [-1.82e-06, -7.31e-07] | -9.58e-07 | -1.2 |
| fp32 shift=on sigma int36 sr | SR | 16 | +3.77e-07 | 3.6e-07 | [-3.89e-07, +1.14e-06] | -2.24e-08 | +1.1 |
| fp16 shift=on omega int36 rne | RNE | 64 | -8.76e-02 | 4.7e-02 | [-1.82e-01, +6.39e-03] | -2.36e-02 | -1.4 |
| fp16 shift=on sigma int36 rne | RNE | 64 | -1.62e-02 | 4.7e-02 | [-1.11e-01, +7.87e-02] | +2.15e-04 | -0.3 |
| fp16 shift=on omega int36 sr | SR | 128 | -2.28e-02 | 9.9e-04 | [-2.48e-02, -2.08e-02] | -2.36e-02 | +0.8 |
| fp16 shift=on sigma int36 sr | SR | 128 | +1.62e-03 | 9.2e-04 | [-2.11e-04, +3.45e-03] | +2.15e-04 | +1.5 |
| bf16 shift=on omega int36 rne | RNE | 64 | -9.37e-01 | 3.0e-02 | [-9.97e-01, -8.76e-01] | -2.20e-01 | -23.6 |
| bf16 shift=on sigma int36 rne | RNE | 64 | -8.89e-01 | 3.4e-02 | [-9.57e-01, -8.21e-01] | +9.81e-04 | -26.2 |
| bf16 shift=on omega int36 sr | SR | 128 | -1.80e-01 | 8.9e-03 | [-1.98e-01, -1.63e-01] | -2.20e-01 | +4.4 |
| bf16 shift=on sigma int36 sr | SR | 128 | +4.54e-02 | 8.2e-03 | [+2.91e-02, +6.17e-02] | +9.81e-04 | +5.4 |

## storage: shear N=32 omega=1.9

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| fp32 shift=on omega rounded rne store=fp16/rne | RNE | 4 | +6.71e-04 | 2.4e-03 | [-6.90e-03, +8.24e-03] | -4.13e-05 | +0.3 |
| fp32 shift=off omega rounded rne store=fp16/rne | RNE | 4 | -3.95e-01 | 3.5e-01 | [-1.51e+00, +7.17e-01] | +3.85e-07 | -1.1 |
| fp32 shift=on sigma int36 rne store=fp16/rne | RNE | 4 | +7.54e-04 | 7.6e-04 | [-1.67e-03, +3.18e-03] | +1.57e-08 | +1.0 |
| fp32 shift=on omega rounded rne store=fp16/sr | SR | 16 | +5.29e-05 | 7.8e-05 | [-1.12e-04, +2.18e-04] | -4.13e-05 | +1.2 |
| fp32 shift=off omega rounded rne store=fp16/sr | SR | 16 | +8.77e-04 | 5.3e-03 | [-1.04e-02, +1.22e-02] | +3.85e-07 | +0.2 |
| fp32 shift=on sigma int36 rne store=fp16/sr | SR | 16 | -3.74e-05 | 9.6e-05 | [-2.41e-04, +1.67e-04] | +1.57e-08 | -0.4 |
| fp32 shift=on omega rounded rne store=bf16/rne | RNE | 4 | -1.99e-02 | 1.6e-02 | [-6.96e-02, +2.98e-02] | -4.13e-05 | -1.3 |
| fp32 shift=off omega rounded rne store=bf16/rne | RNE | 4 | -1.00e+00 | 4.6e-16 | [-1.00e+00, -1.00e+00] | +3.85e-07 | -2164792341912254.5 |
| fp32 shift=on sigma int36 rne store=bf16/rne | RNE | 4 | -2.53e-02 | 2.2e-02 | [-9.47e-02, +4.42e-02] | +1.57e-08 | -1.2 |
| fp32 shift=on omega rounded rne store=bf16/sr | SR | 16 | +1.06e-05 | 7.2e-04 | [-1.53e-03, +1.55e-03] | -4.13e-05 | +0.1 |
| fp32 shift=off omega rounded rne store=bf16/sr | SR | 16 | +1.04e-01 | 5.2e-02 | [-7.80e-03, +2.16e-01] | +3.85e-07 | +2.0 |
| fp32 shift=on sigma int36 rne store=bf16/sr | SR | 16 | -3.48e-04 | 9.5e-04 | [-2.38e-03, +1.68e-03] | +1.57e-08 | -0.4 |

## storage: tgv N=32 omega=1.9

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| fp32 shift=on omega rounded rne store=fp16/rne | RNE | 4 | +5.65e-05 | 1.3e-04 | [-3.68e-04, +4.81e-04] | -2.05e-05 | +0.6 |
| fp32 shift=off omega rounded rne store=fp16/rne | RNE | 4 | -4.00e-02 | 1.7e-02 | [-9.33e-02, +1.33e-02] | +3.85e-07 | -2.4 |
| fp32 shift=on sigma int36 rne store=fp16/rne | RNE | 4 | -5.16e-04 | 3.3e-04 | [-1.56e-03, +5.30e-04] | +1.57e-08 | -1.6 |
| fp32 shift=on omega rounded rne store=fp16/sr | SR | 16 | -4.68e-05 | 6.6e-05 | [-1.88e-04, +9.40e-05] | -2.05e-05 | -0.4 |
| fp32 shift=off omega rounded rne store=fp16/sr | SR | 16 | -2.77e-04 | 3.9e-03 | [-8.56e-03, +8.01e-03] | +3.85e-07 | -0.1 |
| fp32 shift=on sigma int36 rne store=fp16/sr | SR | 16 | -6.20e-05 | 5.3e-05 | [-1.75e-04, +5.10e-05] | +1.57e-08 | -1.2 |
| fp32 shift=on omega rounded rne store=bf16/rne | RNE | 4 | +7.94e-04 | 2.0e-03 | [-5.68e-03, +7.26e-03] | -2.05e-05 | +0.4 |
| fp32 shift=off omega rounded rne store=bf16/rne | RNE | 4 | +4.64e-01 | 1.7e-01 | [-9.02e-02, +1.02e+00] | +3.85e-07 | +2.7 |
| fp32 shift=on sigma int36 rne store=bf16/rne | RNE | 4 | +1.55e-03 | 2.3e-03 | [-5.67e-03, +8.78e-03] | +1.57e-08 | +0.7 |
| fp32 shift=on omega rounded rne store=bf16/sr | SR | 16 | +2.11e-04 | 4.2e-04 | [-6.76e-04, +1.10e-03] | -2.05e-05 | +0.6 |
| fp32 shift=off omega rounded rne store=bf16/sr | SR | 16 | +2.93e-02 | 3.0e-02 | [-3.43e-02, +9.29e-02] | +3.85e-07 | +1.0 |
| fp32 shift=on sigma int36 rne store=bf16/sr | SR | 16 | +3.90e-04 | 2.9e-04 | [-2.36e-04, +1.02e-03] | +1.57e-08 | +1.3 |

## storage: shear N=16 omega=1.99

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| fp32 shift=on omega rounded rne store=fp16/rne | RNE | 64 | +2.17e-05 | 5.0e-04 | [-9.74e-04, +1.02e-03] | -1.13e-04 | +0.3 |
| fp32 shift=off omega rounded rne store=fp16/rne | RNE | 64 | nan | nan | - | +5.17e-07 | +nan |
| fp32 shift=on sigma int36 rne store=fp16/rne | RNE | 64 | -1.01e-03 | 5.1e-04 | [-2.02e-03, +1.13e-05] | -2.24e-08 | -2.0 |
| fp32 shift=on omega rounded rne store=fp16/sr | SR | 128 | -1.38e-04 | 9.2e-05 | [-3.20e-04, +4.45e-05] | -1.13e-04 | -0.3 |
| fp32 shift=off omega rounded rne store=fp16/sr | SR | 128 | +9.64e-02 | 1.2e-02 | [+7.26e-02, +1.20e-01] | +5.17e-07 | +8.0 |
| fp32 shift=on sigma int36 rne store=fp16/sr | SR | 128 | -5.04e-05 | 1.1e-04 | [-2.71e-04, +1.70e-04] | -2.24e-08 | -0.5 |
| fp32 shift=on omega rounded rne store=bf16/rne | RNE | 64 | +2.10e-02 | 5.2e-03 | [+1.06e-02, +3.14e-02] | -1.13e-04 | +4.0 |
| fp32 shift=off omega rounded rne store=bf16/rne | RNE | 64 | nan | nan | - | +5.17e-07 | +nan |
| fp32 shift=on sigma int36 rne store=bf16/rne | RNE | 64 | +2.22e-02 | 4.1e-03 | [+1.39e-02, +3.05e-02] | -2.24e-08 | +5.4 |
| fp32 shift=on omega rounded rne store=bf16/sr | SR | 128 | -4.59e-04 | 8.8e-04 | [-2.19e-03, +1.28e-03] | -1.13e-04 | -0.4 |
| fp32 shift=off omega rounded rne store=bf16/sr | SR | 128 | nan | nan | - | +5.17e-07 | +nan |
| fp32 shift=on sigma int36 rne store=bf16/sr | SR | 128 | -2.70e-04 | 8.1e-04 | [-1.88e-03, +1.34e-03] | -2.24e-08 | -0.3 |

## followup B

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| shear N=16 omega=1.99 U=0.005 bf16 shift=on sigma int36 sr | SR | 64 | +5.88e-03 | 9.9e-03 | [-1.40e-02, +2.58e-02] | +9.81e-04 | +0.5 |
| shear N=16 omega=1.99 U=0.01 bf16 shift=on sigma int36 sr | SR | 64 | +4.31e-02 | 1.1e-02 | [+2.19e-02, +6.43e-02] | +9.81e-04 | +4.0 |
| shear N=16 omega=1.99 U=0.02 bf16 shift=on sigma int36 sr | SR | 64 | +9.27e-02 | 1.2e-02 | [+6.88e-02, +1.16e-01] | +9.81e-04 | +7.7 |
| shear N=16 omega=1.99 U=0.01 lin bf16 shift=on sigma int36 sr | SR | 64 | -1.70e-03 | 9.3e-03 | [-2.04e-02, +1.70e-02] | +9.81e-04 | -0.3 |

## followup C

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| shear N=16 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE | 16 | +1.02e-03 | 1.9e-03 | [-3.05e-03, +5.10e-03] | -4.11e-03 | +2.7 |
| shear N=16 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE | 16 | +8.26e-03 | 1.6e-03 | [+4.86e-03, +1.17e-02] | -2.57e-04 | +5.3 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE | 16 | -1.64e-01 | 5.6e-03 | [-1.76e-01, -1.52e-01] | -4.11e-03 | -28.8 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE | 16 | -1.66e-01 | 3.1e-03 | [-1.72e-01, -1.59e-01] | -2.57e-04 | -52.5 |
| shear N=16 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE | 16 | -5.39e-02 | 1.1e-01 | [-2.85e-01, +1.77e-01] | -2.36e-02 | -0.3 |
| shear N=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE | 16 | -2.72e-02 | 7.7e-02 | [-1.91e-01, +1.37e-01] | +2.15e-04 | -0.4 |
| shear N=32 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE | 16 | +1.75e+00 | 4.6e-01 | [+7.74e-01, +2.73e+00] | -2.36e-02 | +3.9 |
| shear N=32 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE | 16 | +2.18e+00 | 4.6e-01 | [+1.19e+00, +3.16e+00] | +2.15e-04 | +4.7 |

## dense full

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| N=32 omega=1.5 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | +5.95e-03 | 1.8e-03 | [+1.78e-03, +1.01e-02] | +0.00e+00 | +3.4 |
| N=32 omega=1.5 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -1.69e-04 | 4.4e-04 | [-1.06e-03, +7.25e-04] | +0.00e+00 | -0.4 |
| N=32 omega=1.5 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | +4.72e-03 | 6.9e-04 | [+3.09e-03, +6.35e-03] | +0.00e+00 | +6.8 |
| N=32 omega=1.5 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +3.99e-04 | 3.4e-04 | [-2.95e-04, +1.09e-03] | +0.00e+00 | +1.2 |
| N=32 omega=1.5 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -8.04e-01 | 4.4e-02 | [-9.07e-01, -7.00e-01] | +0.00e+00 | -18.3 |
| N=32 omega=1.5 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | -7.28e-04 | 3.6e-03 | [-8.14e-03, +6.69e-03] | +0.00e+00 | -0.2 |
| N=32 omega=1.5 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -7.79e-01 | 3.9e-02 | [-8.72e-01, -6.86e-01] | +0.00e+00 | -19.8 |
| N=32 omega=1.5 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | -1.37e-03 | 2.7e-03 | [-6.91e-03, +4.16e-03] | +0.00e+00 | -0.5 |
| N=32 omega=1.7 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | -2.74e-02 | 2.3e-03 | [-3.28e-02, -2.21e-02] | -7.66e-04 | -11.7 |
| N=32 omega=1.7 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -1.27e-03 | 4.1e-04 | [-2.10e-03, -4.46e-04] | -7.66e-04 | -1.3 |
| N=32 omega=1.7 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | -2.47e-02 | 3.0e-03 | [-3.19e-02, -1.76e-02] | +1.91e-04 | -8.3 |
| N=32 omega=1.7 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +4.67e-04 | 6.6e-04 | [-8.88e-04, +1.82e-03] | +1.91e-04 | +0.4 |
| N=32 omega=1.7 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -8.05e-01 | 9.8e-03 | [-8.28e-01, -7.82e-01] | -1.22e-02 | -81.0 |
| N=32 omega=1.7 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | -1.73e-02 | 5.0e-03 | [-2.75e-02, -7.07e-03] | -1.22e-02 | -1.0 |
| N=32 omega=1.7 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -8.17e-01 | 2.8e-02 | [-8.82e-01, -7.51e-01] | +3.06e-03 | -29.7 |
| N=32 omega=1.7 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | +8.20e-03 | 4.6e-03 | [-1.17e-03, +1.76e-02] | +3.06e-03 | +1.1 |
| N=32 omega=1.8 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | -4.48e-02 | 3.7e-03 | [-5.35e-02, -3.61e-02] | +1.09e-03 | -12.5 |
| N=32 omega=1.8 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | +1.53e-03 | 7.8e-04 | [-5.26e-05, +3.11e-03] | +1.09e-03 | +0.6 |
| N=32 omega=1.8 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | -3.90e-02 | 3.9e-03 | [-4.82e-02, -2.98e-02] | -2.71e-04 | -10.0 |
| N=32 omega=1.8 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +1.35e-03 | 7.6e-04 | [-1.96e-04, +2.90e-03] | -2.71e-04 | +2.1 |
| N=32 omega=1.8 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -7.59e-01 | 1.7e-02 | [-8.00e-01, -7.19e-01] | +1.74e-02 | -45.6 |
| N=32 omega=1.8 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | +1.24e-02 | 5.3e-03 | [+1.69e-03, +2.32e-02] | +1.74e-02 | -0.9 |
| N=32 omega=1.8 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -8.04e-01 | 1.9e-02 | [-8.49e-01, -7.59e-01] | +1.09e-03 | -42.5 |
| N=32 omega=1.8 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | +1.09e-02 | 6.0e-03 | [-1.33e-03, +2.30e-02] | +1.09e-03 | +1.6 |
| N=32 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | -1.59e-01 | 7.2e-03 | [-1.76e-01, -1.42e-01] | -4.11e-03 | -21.4 |
| N=32 omega=1.9 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -3.69e-03 | 1.3e-03 | [-6.36e-03, -1.03e-03] | -4.11e-03 | +0.3 |
| N=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | -1.64e-01 | 4.4e-03 | [-1.74e-01, -1.53e-01] | -2.57e-04 | -36.9 |
| N=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | -1.10e-03 | 8.9e-04 | [-2.92e-03, +7.21e-04] | -2.57e-04 | -0.9 |
| N=32 omega=1.9 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -7.04e-01 | 1.3e-01 | [-1.02e+00, -3.89e-01] | +1.65e-02 | -5.4 |
| N=32 omega=1.9 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | +2.80e-02 | 1.1e-02 | [+5.93e-03, +5.00e-02] | +1.65e-02 | +1.1 |
| N=32 omega=1.9 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -9.13e-01 | 7.9e-02 | [-1.10e+00, -7.26e-01] | +1.03e-03 | -11.6 |
| N=32 omega=1.9 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | +9.92e-03 | 8.8e-03 | [-8.05e-03, +2.79e-02] | +1.03e-03 | +1.0 |
| N=32 omega=1.95 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | -3.92e-01 | 9.5e-02 | [-6.16e-01, -1.67e-01] | -4.01e-03 | -4.1 |
| N=32 omega=1.95 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -3.38e-03 | 1.6e-03 | [-6.61e-03, -1.46e-04] | -4.01e-03 | +0.4 |
| N=32 omega=1.95 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | -3.64e-01 | 4.9e-02 | [-4.79e-01, -2.49e-01] | -2.50e-04 | -7.5 |
| N=32 omega=1.95 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +3.22e-03 | 1.5e-03 | [+1.01e-04, +6.33e-03] | -2.50e-04 | +2.3 |
| N=32 omega=1.95 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -9.72e-01 | 1.7e-01 | [-1.38e+00, -5.66e-01] | -6.40e-02 | -5.3 |
| N=32 omega=1.95 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | -5.99e-02 | 1.5e-02 | [-9.02e-02, -2.97e-02] | -6.40e-02 | +0.3 |
| N=32 omega=1.95 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -9.37e-01 | 9.7e-02 | [-1.17e+00, -7.07e-01] | +1.00e-03 | -9.6 |
| N=32 omega=1.95 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | +4.37e-02 | 1.1e-02 | [+2.02e-02, +6.72e-02] | +1.00e-03 | +3.7 |
| N=32 omega=1.98 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | +3.90e-01 | 2.3e-01 | [-1.58e-01, +9.38e-01] | -2.37e-02 | +1.8 |
| N=32 omega=1.98 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -2.41e-02 | 2.7e-03 | [-2.96e-02, -1.86e-02] | -2.37e-02 | -0.2 |
| N=32 omega=1.98 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | +1.72e-01 | 1.7e-01 | [-2.33e-01, +5.78e-01] | +2.16e-04 | +1.0 |
| N=32 omega=1.98 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +3.65e-03 | 2.8e-03 | [-1.98e-03, +9.28e-03] | +2.16e-04 | +1.2 |
| N=32 omega=1.98 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -1.04e+00 | 1.4e-02 | [-1.07e+00, -1.00e+00] | +1.74e-01 | -83.9 |
| N=32 omega=1.98 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | +2.14e-01 | 2.4e-02 | [+1.65e-01, +2.62e-01] | +1.74e-01 | +1.7 |
| N=32 omega=1.98 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -9.17e-01 | 8.2e-02 | [-1.11e+00, -7.23e-01] | +9.86e-04 | -11.2 |
| N=32 omega=1.98 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | +4.45e-02 | 2.3e-02 | [-2.89e-03, +9.19e-02] | +9.86e-04 | +1.9 |
| N=32 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | -4.51e-01 | 2.4e-01 | [-1.02e+00, +1.21e-01] | -2.36e-02 | -1.8 |
| N=32 omega=1.99 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -2.32e-02 | 4.1e-03 | [-3.15e-02, -1.49e-02] | -2.36e-02 | +0.1 |
| N=32 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | +4.48e-02 | 4.4e-01 | [-9.85e-01, +1.07e+00] | +2.15e-04 | +0.1 |
| N=32 omega=1.99 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +9.28e-03 | 4.2e-03 | [+6.21e-04, +1.79e-02] | +2.15e-04 | +2.1 |
| N=32 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -9.17e-01 | 6.7e-02 | [-1.08e+00, -7.58e-01] | -2.20e-01 | -10.4 |
| N=32 omega=1.99 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | -7.20e-02 | 4.5e-02 | [-1.64e-01, +2.04e-02] | -2.20e-01 | +3.3 |
| N=32 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -6.51e-01 | 2.5e-01 | [-1.25e+00, -5.68e-02] | +9.81e-04 | -2.6 |
| N=32 omega=1.99 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | +2.05e-01 | 5.2e-02 | [+9.80e-02, +3.12e-01] | +9.81e-04 | +3.9 |
| N=32 omega=1.995 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | -7.28e-01 | 7.2e-02 | [-8.98e-01, -5.58e-01] | -2.35e-02 | -9.8 |
| N=32 omega=1.995 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -3.20e-03 | 7.6e-03 | [-1.88e-02, +1.24e-02] | -2.35e-02 | +2.7 |
| N=32 omega=1.995 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | -6.85e-01 | 6.2e-02 | [-8.32e-01, -5.39e-01] | +2.14e-04 | -11.1 |
| N=32 omega=1.995 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +2.31e-02 | 7.2e-03 | [+8.32e-03, +3.78e-02] | +2.14e-04 | +3.2 |
| N=32 omega=1.995 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -1.02e+00 | 2.2e-02 | [-1.08e+00, -9.71e-01] | +5.65e-01 | -71.4 |
| N=32 omega=1.995 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | nan | nan | - | +5.65e-01 | +nan |
| N=32 omega=1.995 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | nan | nan | - | +9.79e-04 | +nan |
| N=32 omega=1.995 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | nan | nan | - | +9.79e-04 | +nan |
| N=16 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | -4.12e-02 | 1.7e-01 | [-4.42e-01, +3.60e-01] | -2.36e-02 | -0.1 |
| N=16 omega=1.99 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -2.60e-02 | 3.0e-03 | [-3.20e-02, -2.00e-02] | -2.36e-02 | -0.8 |
| N=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | -5.08e-02 | 9.6e-02 | [-2.79e-01, +1.77e-01] | +2.15e-04 | -0.5 |
| N=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +1.37e-03 | 2.1e-03 | [-2.99e-03, +5.72e-03] | +2.15e-04 | +0.5 |
| N=16 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | -9.48e-01 | 8.0e-02 | [-1.14e+00, -7.59e-01] | -2.20e-01 | -9.1 |
| N=16 omega=1.99 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | -1.93e-01 | 1.9e-02 | [-2.32e-01, -1.54e-01] | -2.20e-01 | +1.4 |
| N=16 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -7.58e-01 | 6.2e-02 | [-9.04e-01, -6.13e-01] | +9.81e-04 | -12.3 |
| N=16 omega=1.99 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | +5.11e-02 | 2.1e-02 | [+7.78e-03, +9.44e-02] | +9.81e-04 | +2.4 |
| N=64 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE | 8 | nan | nan | - | -2.36e-02 | +nan |
| N=64 omega=1.99 U=0.01 fp16 shift=on omega int36 sr | SR | 32 | -6.15e-03 | 5.8e-03 | [-1.79e-02, +5.60e-03] | -2.36e-02 | +3.0 |
| N=64 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE | 8 | nan | nan | - | +2.15e-04 | +nan |
| N=64 omega=1.99 U=0.01 fp16 shift=on sigma int36 sr | SR | 32 | +6.44e-03 | 6.2e-03 | [-6.24e-03, +1.91e-02] | +2.15e-04 | +1.0 |
| N=64 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE | 8 | nan | nan | - | -2.20e-01 | +nan |
| N=64 omega=1.99 U=0.01 bf16 shift=on omega int36 sr | SR | 32 | nan | nan | - | -2.20e-01 | +nan |
| N=64 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE | 8 | -1.04e+00 | 1.2e-02 | [-1.07e+00, -1.01e+00] | +9.81e-04 | -83.2 |
| N=64 omega=1.99 U=0.01 bf16 shift=on sigma int36 sr | SR | 32 | nan | nan | - | +9.81e-04 | +nan |
| N=32 omega=1.99 U=0.005 fp16 shift=on omega int36 rne | RNE | 8 | -1.34e+00 | 5.1e-01 | [-2.55e+00, -1.37e-01] | -2.36e-02 | -2.6 |
| N=32 omega=1.99 U=0.005 fp16 shift=on omega int36 sr | SR | 32 | -2.23e-02 | 3.8e-03 | [-3.01e-02, -1.45e-02] | -2.36e-02 | +0.3 |
| N=32 omega=1.99 U=0.005 fp16 shift=on sigma int36 rne | RNE | 8 | -1.36e+00 | 4.4e-01 | [-2.41e+00, -3.11e-01] | +2.15e-04 | -3.1 |
| N=32 omega=1.99 U=0.005 fp16 shift=on sigma int36 sr | SR | 32 | +5.85e-03 | 3.8e-03 | [-1.92e-03, +1.36e-02] | +2.15e-04 | +1.5 |
| N=32 omega=1.99 U=0.005 bf16 shift=on omega int36 rne | RNE | 8 | nan | nan | - | -2.20e-01 | +nan |
| N=32 omega=1.99 U=0.005 bf16 shift=on omega int36 sr | SR | 32 | -1.50e-01 | 3.6e-02 | [-2.23e-01, -7.68e-02] | -2.20e-01 | +2.0 |
| N=32 omega=1.99 U=0.005 bf16 shift=on sigma int36 rne | RNE | 8 | nan | nan | - | +9.81e-04 | +nan |
| N=32 omega=1.99 U=0.005 bf16 shift=on sigma int36 sr | SR | 32 | +9.89e-02 | 3.5e-02 | [+2.81e-02, +1.70e-01] | +9.81e-04 | +2.8 |
| N=32 omega=1.99 U=0.02 fp16 shift=on omega int36 rne | RNE | 8 | -4.12e-01 | 2.2e-01 | [-9.39e-01, +1.15e-01] | -2.36e-02 | -1.7 |
| N=32 omega=1.99 U=0.02 fp16 shift=on omega int36 sr | SR | 32 | -1.82e-02 | 4.5e-03 | [-2.74e-02, -9.00e-03] | -2.36e-02 | +1.2 |
| N=32 omega=1.99 U=0.02 fp16 shift=on sigma int36 rne | RNE | 8 | -7.05e-01 | 2.4e-01 | [-1.26e+00, -1.45e-01] | +2.15e-04 | -3.0 |
| N=32 omega=1.99 U=0.02 fp16 shift=on sigma int36 sr | SR | 32 | +1.39e-02 | 5.0e-03 | [+3.65e-03, +2.41e-02] | +2.15e-04 | +2.7 |
| N=32 omega=1.99 U=0.02 bf16 shift=on omega int36 rne | RNE | 8 | -4.64e-01 | 2.3e-01 | [-1.00e+00, +7.68e-02] | -2.20e-01 | -1.1 |
| N=32 omega=1.99 U=0.02 bf16 shift=on omega int36 sr | SR | 32 | nan | nan | - | -2.20e-01 | +nan |
| N=32 omega=1.99 U=0.02 bf16 shift=on sigma int36 rne | RNE | 8 | -4.03e-01 | 2.8e-01 | [-1.06e+00, +2.58e-01] | +9.81e-04 | -1.4 |
| N=32 omega=1.99 U=0.02 bf16 shift=on sigma int36 sr | SR | 32 | nan | nan | - | +9.81e-04 | +nan |

## dense state

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| N=32 omega=1.5 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | -2.81e-04 | 2.7e-04 | [-9.22e-04, +3.61e-04] | +0.00e+00 | -1.0 |
| N=32 omega=1.5 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | -7.57e-05 | 5.2e-05 | [-1.83e-04, +3.11e-05] | +0.00e+00 | -1.4 |
| N=32 omega=1.5 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | -2.42e-04 | 2.8e-04 | [-9.06e-04, +4.21e-04] | +0.00e+00 | -0.9 |
| N=32 omega=1.5 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | -7.57e-05 | 5.2e-05 | [-1.83e-04, +3.11e-05] | +0.00e+00 | -1.4 |
| N=32 omega=1.5 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +5.69e-03 | 4.8e-03 | [-5.64e-03, +1.70e-02] | +0.00e+00 | +1.2 |
| N=32 omega=1.5 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +3.44e-05 | 4.1e-04 | [-7.98e-04, +8.66e-04] | +0.00e+00 | +0.1 |
| N=32 omega=1.5 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +5.69e-03 | 4.8e-03 | [-5.64e-03, +1.70e-02] | +0.00e+00 | +1.2 |
| N=32 omega=1.5 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +3.44e-05 | 4.1e-04 | [-7.98e-04, +8.66e-04] | +0.00e+00 | +0.1 |
| N=32 omega=1.7 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | -1.09e-04 | 8.0e-04 | [-2.01e-03, +1.79e-03] | +0.00e+00 | -0.1 |
| N=32 omega=1.7 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | +7.10e-05 | 6.8e-05 | [-6.84e-05, +2.10e-04] | +0.00e+00 | +1.0 |
| N=32 omega=1.7 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | -1.09e-04 | 8.0e-04 | [-2.01e-03, +1.79e-03] | +0.00e+00 | -0.1 |
| N=32 omega=1.7 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | +7.10e-05 | 6.8e-05 | [-6.84e-05, +2.10e-04] | +0.00e+00 | +1.0 |
| N=32 omega=1.7 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | -3.47e-03 | 5.5e-03 | [-1.65e-02, +9.54e-03] | +0.00e+00 | -0.6 |
| N=32 omega=1.7 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | -7.88e-05 | 6.3e-04 | [-1.36e-03, +1.20e-03] | +0.00e+00 | -0.1 |
| N=32 omega=1.7 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | -3.47e-03 | 5.5e-03 | [-1.65e-02, +9.54e-03] | +0.00e+00 | -0.6 |
| N=32 omega=1.7 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | -7.88e-05 | 6.3e-04 | [-1.36e-03, +1.20e-03] | +0.00e+00 | -0.1 |
| N=32 omega=1.8 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | -2.56e-04 | 5.2e-04 | [-1.48e-03, +9.66e-04] | +0.00e+00 | -0.5 |
| N=32 omega=1.8 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | +3.07e-05 | 8.3e-05 | [-1.38e-04, +1.99e-04] | +0.00e+00 | +0.4 |
| N=32 omega=1.8 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | +3.45e-05 | 5.7e-04 | [-1.32e-03, +1.39e-03] | +0.00e+00 | +0.1 |
| N=32 omega=1.8 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | +3.07e-05 | 8.3e-05 | [-1.38e-04, +1.99e-04] | +0.00e+00 | +0.4 |
| N=32 omega=1.8 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | -9.40e-02 | 2.1e-02 | [-1.45e-01, -4.36e-02] | +0.00e+00 | -4.4 |
| N=32 omega=1.8 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +1.84e-04 | 6.5e-04 | [-1.14e-03, +1.51e-03] | +0.00e+00 | +0.3 |
| N=32 omega=1.8 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | -9.40e-02 | 2.1e-02 | [-1.45e-01, -4.36e-02] | +0.00e+00 | -4.4 |
| N=32 omega=1.8 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +1.84e-04 | 6.5e-04 | [-1.14e-03, +1.51e-03] | +0.00e+00 | +0.3 |
| N=32 omega=1.9 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | +6.55e-04 | 1.0e-03 | [-1.72e-03, +3.03e-03] | +0.00e+00 | +0.7 |
| N=32 omega=1.9 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | -7.95e-05 | 1.2e-04 | [-3.21e-04, +1.62e-04] | +0.00e+00 | -0.7 |
| N=32 omega=1.9 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | +5.64e-04 | 1.0e-03 | [-1.81e-03, +2.93e-03] | +0.00e+00 | +0.6 |
| N=32 omega=1.9 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | -7.95e-05 | 1.2e-04 | [-3.21e-04, +1.62e-04] | +0.00e+00 | -0.7 |
| N=32 omega=1.9 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | -5.53e-02 | 5.0e-02 | [-1.72e-01, +6.18e-02] | +0.00e+00 | -1.1 |
| N=32 omega=1.9 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +9.51e-04 | 9.3e-04 | [-9.40e-04, +2.84e-03] | +0.00e+00 | +1.0 |
| N=32 omega=1.9 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | -5.53e-02 | 5.0e-02 | [-1.72e-01, +6.18e-02] | +0.00e+00 | -1.1 |
| N=32 omega=1.9 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +9.51e-04 | 9.3e-04 | [-9.40e-04, +2.84e-03] | +0.00e+00 | +1.0 |
| N=32 omega=1.95 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | -1.84e-03 | 1.4e-03 | [-5.21e-03, +1.53e-03] | +0.00e+00 | -1.3 |
| N=32 omega=1.95 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | -7.26e-05 | 1.9e-04 | [-4.69e-04, +3.23e-04] | +0.00e+00 | -0.4 |
| N=32 omega=1.95 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | -1.78e-03 | 1.5e-03 | [-5.21e-03, +1.65e-03] | +0.00e+00 | -1.2 |
| N=32 omega=1.95 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | -7.26e-05 | 1.9e-04 | [-4.69e-04, +3.23e-04] | +0.00e+00 | -0.4 |
| N=32 omega=1.95 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +7.88e-03 | 8.0e-03 | [-1.10e-02, +2.67e-02] | +0.00e+00 | +1.0 |
| N=32 omega=1.95 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +1.81e-03 | 1.3e-03 | [-8.85e-04, +4.51e-03] | +0.00e+00 | +1.4 |
| N=32 omega=1.95 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +1.08e-02 | 7.8e-03 | [-7.64e-03, +2.92e-02] | +0.00e+00 | +1.4 |
| N=32 omega=1.95 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +1.81e-03 | 1.3e-03 | [-8.85e-04, +4.51e-03] | +0.00e+00 | +1.4 |
| N=32 omega=1.98 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | +3.74e-03 | 1.9e-03 | [-7.51e-04, +8.24e-03] | +0.00e+00 | +2.0 |
| N=32 omega=1.98 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | +3.84e-04 | 2.9e-04 | [-2.01e-04, +9.69e-04] | +0.00e+00 | +1.3 |
| N=32 omega=1.98 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | +3.12e-03 | 1.9e-03 | [-1.44e-03, +7.68e-03] | +0.00e+00 | +1.6 |
| N=32 omega=1.98 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | +3.84e-04 | 2.9e-04 | [-2.01e-04, +9.69e-04] | +0.00e+00 | +1.3 |
| N=32 omega=1.98 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +4.08e-02 | 8.6e-03 | [+2.05e-02, +6.10e-02] | +0.00e+00 | +4.8 |
| N=32 omega=1.98 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +5.60e-03 | 2.2e-03 | [+1.08e-03, +1.01e-02] | +0.00e+00 | +2.5 |
| N=32 omega=1.98 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +2.47e-02 | 1.4e-02 | [-8.10e-03, +5.74e-02] | +0.00e+00 | +1.8 |
| N=32 omega=1.98 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +5.60e-03 | 2.2e-03 | [+1.08e-03, +1.01e-02] | +0.00e+00 | +2.5 |
| N=32 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | -2.99e-03 | 2.5e-03 | [-8.90e-03, +2.92e-03] | +0.00e+00 | -1.2 |
| N=32 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | +4.99e-05 | 3.6e-04 | [-6.82e-04, +7.82e-04] | +0.00e+00 | +0.1 |
| N=32 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | -3.65e-03 | 2.9e-03 | [-1.05e-02, +3.18e-03] | +0.00e+00 | -1.3 |
| N=32 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | +4.99e-05 | 3.6e-04 | [-6.82e-04, +7.82e-04] | +0.00e+00 | +0.1 |
| N=32 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +8.23e-02 | 2.4e-02 | [+2.54e-02, +1.39e-01] | +0.00e+00 | +3.4 |
| N=32 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +1.07e-03 | 3.7e-03 | [-6.52e-03, +8.67e-03] | +0.00e+00 | +0.3 |
| N=32 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +8.23e-02 | 2.4e-02 | [+2.54e-02, +1.39e-01] | +0.00e+00 | +3.4 |
| N=32 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +1.07e-03 | 3.7e-03 | [-6.52e-03, +8.67e-03] | +0.00e+00 | +0.3 |
| N=32 omega=1.995 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | +3.95e-03 | 4.5e-03 | [-6.73e-03, +1.46e-02] | +0.00e+00 | +0.9 |
| N=32 omega=1.995 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | +6.27e-05 | 5.0e-04 | [-9.62e-04, +1.09e-03] | +0.00e+00 | +0.1 |
| N=32 omega=1.995 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | +5.24e-03 | 4.1e-03 | [-4.35e-03, +1.48e-02] | +0.00e+00 | +1.3 |
| N=32 omega=1.995 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | +6.27e-05 | 5.0e-04 | [-9.62e-04, +1.09e-03] | +0.00e+00 | +0.1 |
| N=32 omega=1.995 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +1.44e-01 | 2.2e-02 | [+9.11e-02, +1.96e-01] | +0.00e+00 | +6.5 |
| N=32 omega=1.995 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +3.06e-02 | 6.8e-03 | [+1.67e-02, +4.44e-02] | +0.00e+00 | +4.5 |
| N=32 omega=1.995 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +1.37e-01 | 2.6e-02 | [+7.61e-02, +1.98e-01] | +0.00e+00 | +5.3 |
| N=32 omega=1.995 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +3.06e-02 | 6.8e-03 | [+1.67e-02, +4.44e-02] | +0.00e+00 | +4.5 |
| N=16 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | +4.93e-03 | 1.2e-03 | [+2.08e-03, +7.78e-03] | +0.00e+00 | +4.1 |
| N=16 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | -4.74e-04 | 2.7e-04 | [-1.03e-03, +7.82e-05] | +0.00e+00 | -1.8 |
| N=16 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | +4.93e-03 | 1.2e-03 | [+2.08e-03, +7.78e-03] | +0.00e+00 | +4.1 |
| N=16 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | -4.74e-04 | 2.7e-04 | [-1.03e-03, +7.82e-05] | +0.00e+00 | -1.8 |
| N=16 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +3.93e-02 | 1.0e-02 | [+1.46e-02, +6.41e-02] | +0.00e+00 | +3.8 |
| N=16 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | -9.44e-04 | 2.4e-03 | [-5.85e-03, +3.96e-03] | +0.00e+00 | -0.4 |
| N=16 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +3.93e-02 | 1.0e-02 | [+1.46e-02, +6.41e-02] | +0.00e+00 | +3.8 |
| N=16 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | -9.44e-04 | 2.4e-03 | [-5.85e-03, +3.96e-03] | +0.00e+00 | -0.4 |
| N=64 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | +3.43e-03 | 4.7e-03 | [-7.62e-03, +1.45e-02] | +0.00e+00 | +0.7 |
| N=64 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | +8.46e-04 | 6.4e-04 | [-4.70e-04, +2.16e-03] | +0.00e+00 | +1.3 |
| N=64 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | +2.15e-03 | 4.3e-03 | [-8.07e-03, +1.24e-02] | +0.00e+00 | +0.5 |
| N=64 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | +8.46e-04 | 6.4e-04 | [-4.70e-04, +2.16e-03] | +0.00e+00 | +1.3 |
| N=64 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +2.24e-01 | 1.5e-02 | [+1.90e-01, +2.59e-01] | +0.00e+00 | +15.2 |
| N=64 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +4.77e-02 | 1.1e-02 | [+2.59e-02, +6.94e-02] | +0.00e+00 | +4.5 |
| N=64 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +2.20e-01 | 1.5e-02 | [+1.86e-01, +2.55e-01] | +0.00e+00 | +15.1 |
| N=64 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +4.77e-02 | 1.1e-02 | [+2.59e-02, +6.94e-02] | +0.00e+00 | +4.5 |
| N=32 omega=1.99 U=0.005 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | -1.12e-04 | 1.6e-03 | [-3.90e-03, +3.67e-03] | +0.00e+00 | -0.1 |
| N=32 omega=1.99 U=0.005 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | -2.68e-04 | 4.3e-04 | [-1.14e-03, +6.01e-04] | +0.00e+00 | -0.6 |
| N=32 omega=1.99 U=0.005 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | -2.53e-04 | 1.6e-03 | [-4.06e-03, +3.56e-03] | +0.00e+00 | -0.2 |
| N=32 omega=1.99 U=0.005 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | -2.68e-04 | 4.3e-04 | [-1.14e-03, +6.01e-04] | +0.00e+00 | -0.6 |
| N=32 omega=1.99 U=0.005 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +1.13e-01 | 2.6e-02 | [+5.18e-02, +1.74e-01] | +0.00e+00 | +4.4 |
| N=32 omega=1.99 U=0.005 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +1.61e-03 | 3.5e-03 | [-5.46e-03, +8.67e-03] | +0.00e+00 | +0.5 |
| N=32 omega=1.99 U=0.005 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +1.14e-01 | 2.5e-02 | [+5.46e-02, +1.74e-01] | +0.00e+00 | +4.5 |
| N=32 omega=1.99 U=0.005 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +1.61e-03 | 3.5e-03 | [-5.46e-03, +8.67e-03] | +0.00e+00 | +0.5 |
| N=32 omega=1.99 U=0.02 fp64 shift=on omega int36 rne store=fp16/rne | RNE | 8 | +3.58e-03 | 2.6e-03 | [-2.65e-03, +9.81e-03] | +0.00e+00 | +1.4 |
| N=32 omega=1.99 U=0.02 fp64 shift=on omega int36 rne store=fp16/sr | SR | 32 | +2.64e-04 | 3.3e-04 | [-4.10e-04, +9.39e-04] | +0.00e+00 | +0.8 |
| N=32 omega=1.99 U=0.02 fp64 shift=on sigma int36 rne store=fp16/rne | RNE | 8 | +4.26e-03 | 2.5e-03 | [-1.72e-03, +1.02e-02] | +0.00e+00 | +1.7 |
| N=32 omega=1.99 U=0.02 fp64 shift=on sigma int36 rne store=fp16/sr | SR | 32 | +2.64e-04 | 3.3e-04 | [-4.10e-04, +9.39e-04] | +0.00e+00 | +0.8 |
| N=32 omega=1.99 U=0.02 fp64 shift=on omega int36 rne store=bf16/rne | RNE | 8 | +1.31e-01 | 4.4e-02 | [+2.76e-02, +2.34e-01] | +0.00e+00 | +3.0 |
| N=32 omega=1.99 U=0.02 fp64 shift=on omega int36 rne store=bf16/sr | SR | 32 | +1.57e-02 | 4.8e-03 | [+5.85e-03, +2.55e-02] | +0.00e+00 | +3.3 |
| N=32 omega=1.99 U=0.02 fp64 shift=on sigma int36 rne store=bf16/rne | RNE | 8 | +1.31e-01 | 4.4e-02 | [+2.76e-02, +2.34e-01] | +0.00e+00 | +3.0 |
| N=32 omega=1.99 U=0.02 fp64 shift=on sigma int36 rne store=bf16/sr | SR | 32 | +1.57e-02 | 4.8e-03 | [+5.85e-03, +2.55e-02] | +0.00e+00 | +3.3 |

## dense coef

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| N=32 omega=1.5 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -1.07e-14 | nan | - | +0.00e+00 | +nan |
| N=32 omega=1.5 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | -9.44e-15 | nan | - | +0.00e+00 | +nan |
| N=32 omega=1.5 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | -1.07e-14 | nan | - | +0.00e+00 | +nan |
| N=32 omega=1.5 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | -9.44e-15 | nan | - | +0.00e+00 | +nan |
| N=32 omega=1.7 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -7.66e-04 | nan | - | -7.66e-04 | +nan |
| N=32 omega=1.7 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | +1.91e-04 | nan | - | +1.91e-04 | +nan |
| N=32 omega=1.7 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | -1.22e-02 | nan | - | -1.22e-02 | +nan |
| N=32 omega=1.7 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +3.06e-03 | nan | - | +3.06e-03 | +nan |
| N=32 omega=1.8 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | +1.09e-03 | nan | - | +1.09e-03 | +nan |
| N=32 omega=1.8 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | -2.71e-04 | nan | - | -2.71e-04 | +nan |
| N=32 omega=1.8 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | +1.74e-02 | nan | - | +1.74e-02 | +nan |
| N=32 omega=1.8 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +1.09e-03 | nan | - | +1.09e-03 | +nan |
| N=32 omega=1.9 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -4.11e-03 | nan | - | -4.11e-03 | +nan |
| N=32 omega=1.9 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | -2.57e-04 | nan | - | -2.57e-04 | +nan |
| N=32 omega=1.9 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | +1.65e-02 | nan | - | +1.65e-02 | +nan |
| N=32 omega=1.9 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +1.03e-03 | nan | - | +1.03e-03 | +nan |
| N=32 omega=1.95 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -4.01e-03 | nan | - | -4.01e-03 | +nan |
| N=32 omega=1.95 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | -2.50e-04 | nan | - | -2.50e-04 | +nan |
| N=32 omega=1.95 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | -6.40e-02 | nan | - | -6.40e-02 | +nan |
| N=32 omega=1.95 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +1.00e-03 | nan | - | +1.00e-03 | +nan |
| N=32 omega=1.98 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -2.37e-02 | nan | - | -2.37e-02 | +nan |
| N=32 omega=1.98 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | +2.16e-04 | nan | - | +2.16e-04 | +nan |
| N=32 omega=1.98 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | +1.74e-01 | nan | - | +1.74e-01 | +nan |
| N=32 omega=1.98 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +9.86e-04 | nan | - | +9.86e-04 | +nan |
| N=32 omega=1.99 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -2.36e-02 | nan | - | -2.36e-02 | +nan |
| N=32 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | +2.15e-04 | nan | - | +2.15e-04 | +nan |
| N=32 omega=1.99 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | -2.20e-01 | nan | - | -2.20e-01 | +nan |
| N=32 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +9.81e-04 | nan | - | +9.81e-04 | +nan |
| N=32 omega=1.995 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -2.35e-02 | nan | - | -2.35e-02 | +nan |
| N=32 omega=1.995 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | +2.14e-04 | nan | - | +2.14e-04 | +nan |
| N=32 omega=1.995 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | +5.65e-01 | nan | - | +5.65e-01 | +nan |
| N=32 omega=1.995 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +9.79e-04 | nan | - | +9.79e-04 | +nan |
| N=16 omega=1.99 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -2.36e-02 | nan | - | -2.36e-02 | +nan |
| N=16 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | +2.15e-04 | nan | - | +2.15e-04 | +nan |
| N=16 omega=1.99 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | -2.20e-01 | nan | - | -2.20e-01 | +nan |
| N=16 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +9.81e-04 | nan | - | +9.81e-04 | +nan |
| N=64 omega=1.99 U=0.01 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -2.36e-02 | nan | - | -2.36e-02 | +nan |
| N=64 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | +2.15e-04 | nan | - | +2.15e-04 | +nan |
| N=64 omega=1.99 U=0.01 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | -2.20e-01 | nan | - | -2.20e-01 | +nan |
| N=64 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +9.81e-04 | nan | - | +9.81e-04 | +nan |
| N=32 omega=1.99 U=0.005 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -2.36e-02 | nan | - | -2.36e-02 | +nan |
| N=32 omega=1.99 U=0.005 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | +2.15e-04 | nan | - | +2.15e-04 | +nan |
| N=32 omega=1.99 U=0.005 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | -2.20e-01 | nan | - | -2.20e-01 | +nan |
| N=32 omega=1.99 U=0.005 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +9.81e-04 | nan | - | +9.81e-04 | +nan |
| N=32 omega=1.99 U=0.02 fp64 shift=on omega int36 rne coef=fp16 | RNE | 1 | -2.36e-02 | nan | - | -2.36e-02 | +nan |
| N=32 omega=1.99 U=0.02 fp64 shift=on sigma int36 rne coef=fp16 | RNE | 1 | +2.15e-04 | nan | - | +2.15e-04 | +nan |
| N=32 omega=1.99 U=0.02 fp64 shift=on omega int36 rne coef=bf16 | RNE | 1 | -2.20e-01 | nan | - | -2.20e-01 | +nan |
| N=32 omega=1.99 U=0.02 fp64 shift=on sigma int36 rne coef=bf16 | RNE | 1 | +9.81e-04 | nan | - | +9.81e-04 | +nan |

## poiseuille M (uc)

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| H=8 omega=1.5 U=0.01 fp32 shift=on omega rounded rne | RNE | 1 | +4.38e-06 | nan | - | nan | +nan |
| H=8 omega=1.5 U=0.01 fp32 shift=on omega int36 rne | RNE | 1 | -6.27e-07 | nan | - | -1.07e-08 | +nan |
| H=8 omega=1.5 U=0.01 fp32 shift=on sigma rounded rne | RNE | 1 | +4.90e-06 | nan | - | nan | +nan |
| H=8 omega=1.5 U=0.01 fp32 shift=on sigma int36 rne | RNE | 1 | -1.13e-06 | nan | - | -1.07e-08 | +nan |
| H=8 omega=1.5 U=0.01 fp32 shift=on omega rounded sr | SR | 16 | +1.32e-06 | 8.5e-08 | [+1.14e-06, +1.50e-06] | nan | +nan |
| H=8 omega=1.5 U=0.01 fp32 shift=on omega int36 sr | SR | 16 | -5.19e-08 | 6.5e-08 | [-1.90e-07, +8.61e-08] | -1.07e-08 | -0.6 |
| H=8 omega=1.5 U=0.01 fp32 shift=on sigma rounded sr | SR | 16 | +1.47e-06 | 7.4e-08 | [+1.31e-06, +1.63e-06] | nan | +nan |
| H=8 omega=1.5 U=0.01 fp32 shift=on sigma int36 sr | SR | 16 | -1.12e-07 | 7.3e-08 | [-2.68e-07, +4.48e-08] | -1.07e-08 | -1.4 |
| H=8 omega=1.5 U=0.01 fp16 shift=on omega rounded rne | RNE | 1 | -2.30e-02 | nan | - | nan | +nan |
| H=8 omega=1.5 U=0.01 fp16 shift=on omega int36 rne | RNE | 1 | -7.10e-02 | nan | - | -7.25e-05 | +nan |
| H=8 omega=1.5 U=0.01 fp16 shift=on sigma rounded rne | RNE | 1 | -5.64e-02 | nan | - | nan | +nan |
| H=8 omega=1.5 U=0.01 fp16 shift=on sigma int36 rne | RNE | 1 | -7.88e-02 | nan | - | -7.25e-05 | +nan |
| H=8 omega=1.5 U=0.01 fp16 shift=on omega rounded sr | SR | 16 | -4.31e-02 | 6.8e-04 | [-4.45e-02, -4.16e-02] | nan | +nan |
| H=8 omega=1.5 U=0.01 fp16 shift=on omega int36 sr | SR | 16 | +6.21e-04 | 9.7e-04 | [-1.44e-03, +2.69e-03] | -7.25e-05 | +0.7 |
| H=8 omega=1.5 U=0.01 fp16 shift=on sigma rounded sr | SR | 16 | -4.14e-02 | 6.9e-04 | [-4.29e-02, -4.00e-02] | nan | +nan |
| H=8 omega=1.5 U=0.01 fp16 shift=on sigma int36 sr | SR | 16 | +4.52e-05 | 5.0e-04 | [-1.03e-03, +1.12e-03] | -7.25e-05 | +0.2 |
| H=8 omega=1.5 U=0.01 bf16 shift=on omega rounded rne | RNE | 1 | +4.36e-01 | nan | - | nan | +nan |
| H=8 omega=1.5 U=0.01 bf16 shift=on omega int36 rne | RNE | 1 | -4.32e-01 | nan | - | +1.36e-03 | +nan |
| H=8 omega=1.5 U=0.01 bf16 shift=on sigma rounded rne | RNE | 1 | +6.75e-02 | nan | - | nan | +nan |
| H=8 omega=1.5 U=0.01 bf16 shift=on sigma int36 rne | RNE | 1 | -4.28e-01 | nan | - | +1.36e-03 | +nan |
| H=8 omega=1.5 U=0.01 bf16 shift=on omega rounded sr | SR | 16 | +5.15e-01 | 1.1e-02 | [+4.92e-01, +5.38e-01] | nan | +nan |
| H=8 omega=1.5 U=0.01 bf16 shift=on omega int36 sr | SR | 16 | +3.99e-03 | 7.3e-03 | [-1.16e-02, +1.96e-02] | +1.36e-03 | +0.4 |
| H=8 omega=1.5 U=0.01 bf16 shift=on sigma rounded sr | SR | 16 | +5.17e-01 | 1.2e-02 | [+4.92e-01, +5.42e-01] | nan | +nan |
| H=8 omega=1.5 U=0.01 bf16 shift=on sigma int36 sr | SR | 16 | +1.22e-03 | 5.9e-03 | [-1.14e-02, +1.39e-02] | +1.36e-03 | -0.0 |
| H=8 omega=1.5 U=0.01 fp16 shift=off sigma int36 rne | RNE | 1 | -9.96e-01 | nan | - | -7.25e-05 | +nan |
| H=8 omega=1.5 U=0.01 fp16 shift=off sigma int36 sr | SR | 16 | -5.60e-04 | 6.8e-03 | [-1.51e-02, +1.40e-02] | -7.25e-05 | -0.1 |
| H=8 omega=1.9 U=0.01 fp32 shift=on omega rounded rne | RNE | 1 | +4.13e-05 | nan | - | nan | +nan |
| H=8 omega=1.9 U=0.01 fp32 shift=on omega int36 rne | RNE | 1 | +4.33e-05 | nan | - | -2.25e-07 | +nan |
| H=8 omega=1.9 U=0.01 fp32 shift=on sigma rounded rne | RNE | 1 | +3.14e-05 | nan | - | nan | +nan |
| H=8 omega=1.9 U=0.01 fp32 shift=on sigma int36 rne | RNE | 1 | +2.78e-05 | nan | - | +1.11e-08 | +nan |
| H=8 omega=1.9 U=0.01 fp32 shift=on omega rounded sr | SR | 16 | +9.98e-06 | 2.3e-07 | [+9.49e-06, +1.05e-05] | nan | +nan |
| H=8 omega=1.9 U=0.01 fp32 shift=on omega int36 sr | SR | 16 | -3.52e-07 | 3.6e-07 | [-1.11e-06, +4.09e-07] | -2.25e-07 | -0.4 |
| H=8 omega=1.9 U=0.01 fp32 shift=on sigma rounded sr | SR | 16 | +1.10e-05 | 2.1e-07 | [+1.05e-05, +1.14e-05] | nan | +nan |
| H=8 omega=1.9 U=0.01 fp32 shift=on sigma int36 sr | SR | 16 | -1.29e-07 | 2.6e-07 | [-6.93e-07, +4.35e-07] | +1.11e-08 | -0.5 |
| H=8 omega=1.9 U=0.01 fp16 shift=on omega rounded rne | RNE | 1 | -4.64e-01 | nan | - | nan | +nan |
| H=8 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE | 1 | +9.10e-02 | nan | - | +3.45e-03 | +nan |
| H=8 omega=1.9 U=0.01 fp16 shift=on sigma rounded rne | RNE | 1 | -4.63e-01 | nan | - | nan | +nan |
| H=8 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE | 1 | +5.97e-02 | nan | - | -6.05e-04 | +nan |
| H=8 omega=1.9 U=0.01 fp16 shift=on omega rounded sr | SR | 16 | -2.67e-01 | 1.1e-03 | [-2.70e-01, -2.65e-01] | nan | +nan |
| H=8 omega=1.9 U=0.01 fp16 shift=on omega int36 sr | SR | 16 | +1.93e-03 | 1.7e-03 | [-1.74e-03, +5.61e-03] | +3.45e-03 | -0.9 |
| H=8 omega=1.9 U=0.01 fp16 shift=on sigma rounded sr | SR | 16 | -2.69e-01 | 1.1e-03 | [-2.71e-01, -2.67e-01] | nan | +nan |
| H=8 omega=1.9 U=0.01 fp16 shift=on sigma int36 sr | SR | 16 | +8.55e-04 | 2.4e-03 | [-4.36e-03, +6.07e-03] | -6.05e-04 | +0.6 |
| H=8 omega=1.9 U=0.01 bf16 shift=on omega rounded rne | RNE | 1 | -8.02e-01 | nan | - | nan | +nan |
| H=8 omega=1.9 U=0.01 bf16 shift=on omega int36 rne | RNE | 1 | -6.95e-01 | nan | - | -1.58e-02 | +nan |
| H=8 omega=1.9 U=0.01 bf16 shift=on sigma rounded rne | RNE | 1 | -1.49e+00 | nan | - | nan | +nan |
| H=8 omega=1.9 U=0.01 bf16 shift=on sigma int36 rne | RNE | 1 | -8.09e-01 | nan | - | -9.30e-04 | +nan |
| H=8 omega=1.9 U=0.01 bf16 shift=on omega rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=8 omega=1.9 U=0.01 bf16 shift=on omega int36 sr | SR | 16 | -8.33e-03 | 2.2e-02 | [-5.58e-02, +3.91e-02] | -1.58e-02 | +0.3 |
| H=8 omega=1.9 U=0.01 bf16 shift=on sigma rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=8 omega=1.9 U=0.01 bf16 shift=on sigma int36 sr | SR | 16 | +3.74e-03 | 1.8e-02 | [-3.52e-02, +4.27e-02] | -9.30e-04 | +0.3 |
| H=8 omega=1.9 U=0.01 fp16 shift=off sigma int36 rne | RNE | 1 | -9.99e-01 | nan | - | -6.05e-04 | +nan |
| H=8 omega=1.9 U=0.01 fp16 shift=off sigma int36 sr | SR | 16 | +2.75e-02 | 2.1e-02 | [-1.77e-02, +7.28e-02] | -6.05e-04 | +1.3 |
| H=16 omega=1.5 U=0.01 fp32 shift=on omega rounded rne | RNE | 1 | +2.02e-05 | nan | - | nan | +nan |
| H=16 omega=1.5 U=0.01 fp32 shift=on omega int36 rne | RNE | 1 | +6.07e-06 | nan | - | -1.07e-08 | +nan |
| H=16 omega=1.5 U=0.01 fp32 shift=on sigma rounded rne | RNE | 1 | +2.00e-05 | nan | - | nan | +nan |
| H=16 omega=1.5 U=0.01 fp32 shift=on sigma int36 rne | RNE | 1 | +4.77e-06 | nan | - | -1.07e-08 | +nan |
| H=16 omega=1.5 U=0.01 fp32 shift=on omega rounded sr | SR | 16 | +5.22e-06 | 1.3e-07 | [+4.95e-06, +5.49e-06] | nan | +nan |
| H=16 omega=1.5 U=0.01 fp32 shift=on omega int36 sr | SR | 16 | -2.55e-07 | 1.5e-07 | [-5.65e-07, +5.51e-08] | -1.07e-08 | -1.7 |
| H=16 omega=1.5 U=0.01 fp32 shift=on sigma rounded sr | SR | 16 | +5.41e-06 | 1.2e-07 | [+5.16e-06, +5.66e-06] | nan | +nan |
| H=16 omega=1.5 U=0.01 fp32 shift=on sigma int36 sr | SR | 16 | +1.46e-07 | 1.1e-07 | [-9.51e-08, +3.88e-07] | -1.07e-08 | +1.4 |
| H=16 omega=1.5 U=0.01 fp16 shift=on omega rounded rne | RNE | 1 | -3.00e-01 | nan | - | nan | +nan |
| H=16 omega=1.5 U=0.01 fp16 shift=on omega int36 rne | RNE | 1 | -1.52e-01 | nan | - | +7.86e-04 | +nan |
| H=16 omega=1.5 U=0.01 fp16 shift=on sigma rounded rne | RNE | 1 | -3.04e-01 | nan | - | nan | +nan |
| H=16 omega=1.5 U=0.01 fp16 shift=on sigma int36 rne | RNE | 1 | -2.08e-01 | nan | - | +7.86e-04 | +nan |
| H=16 omega=1.5 U=0.01 fp16 shift=on omega rounded sr | SR | 16 | -1.50e-01 | 5.2e-04 | [-1.51e-01, -1.49e-01] | nan | +nan |
| H=16 omega=1.5 U=0.01 fp16 shift=on omega int36 sr | SR | 16 | +2.68e-04 | 1.2e-03 | [-2.27e-03, +2.80e-03] | +7.86e-04 | -0.4 |
| H=16 omega=1.5 U=0.01 fp16 shift=on sigma rounded sr | SR | 16 | -1.50e-01 | 7.1e-04 | [-1.51e-01, -1.48e-01] | nan | +nan |
| H=16 omega=1.5 U=0.01 fp16 shift=on sigma int36 sr | SR | 16 | +1.31e-03 | 9.8e-04 | [-7.70e-04, +3.39e-03] | +7.86e-04 | +0.5 |
| H=16 omega=1.5 U=0.01 bf16 shift=on omega rounded rne | RNE | 1 | +2.48e-01 | nan | - | nan | +nan |
| H=16 omega=1.5 U=0.01 bf16 shift=on omega int36 rne | RNE | 1 | -8.60e-01 | nan | - | +1.36e-03 | +nan |
| H=16 omega=1.5 U=0.01 bf16 shift=on sigma rounded rne | RNE | 1 | +2.43e-01 | nan | - | nan | +nan |
| H=16 omega=1.5 U=0.01 bf16 shift=on sigma int36 rne | RNE | 1 | -8.60e-01 | nan | - | +1.36e-03 | +nan |
| H=16 omega=1.5 U=0.01 bf16 shift=on omega rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=16 omega=1.5 U=0.01 bf16 shift=on omega int36 sr | SR | 16 | -9.63e-03 | 7.6e-03 | [-2.59e-02, +6.63e-03] | +1.36e-03 | -1.4 |
| H=16 omega=1.5 U=0.01 bf16 shift=on sigma rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=16 omega=1.5 U=0.01 bf16 shift=on sigma int36 sr | SR | 16 | +1.30e-02 | 7.7e-03 | [-3.43e-03, +2.94e-02] | +1.36e-03 | +1.5 |
| H=16 omega=1.5 U=0.01 fp16 shift=off sigma int36 rne | RNE | 1 | -9.99e-01 | nan | - | +7.86e-04 | +nan |
| H=16 omega=1.5 U=0.01 fp16 shift=off sigma int36 sr | SR | 16 | -1.47e-02 | 7.1e-03 | [-2.98e-02, +3.68e-04] | +7.86e-04 | -2.2 |
| H=16 omega=1.9 U=0.01 fp32 shift=on omega rounded rne | RNE | 1 | +1.20e-04 | nan | - | nan | +nan |
| H=16 omega=1.9 U=0.01 fp32 shift=on omega int36 rne | RNE | 1 | +1.13e-04 | nan | - | -2.25e-07 | +nan |
| H=16 omega=1.9 U=0.01 fp32 shift=on sigma rounded rne | RNE | 1 | +1.52e-04 | nan | - | nan | +nan |
| H=16 omega=1.9 U=0.01 fp32 shift=on sigma int36 rne | RNE | 1 | +1.25e-04 | nan | - | +1.11e-08 | +nan |
| H=16 omega=1.9 U=0.01 fp32 shift=on omega rounded sr | SR | 16 | +4.26e-05 | 3.9e-07 | [+4.17e-05, +4.34e-05] | nan | +nan |
| H=16 omega=1.9 U=0.01 fp32 shift=on omega int36 sr | SR | 16 | -3.78e-07 | 3.9e-07 | [-1.22e-06, +4.63e-07] | -2.25e-07 | -0.4 |
| H=16 omega=1.9 U=0.01 fp32 shift=on sigma rounded sr | SR | 16 | +4.17e-05 | 4.6e-07 | [+4.07e-05, +4.27e-05] | nan | +nan |
| H=16 omega=1.9 U=0.01 fp32 shift=on sigma int36 sr | SR | 16 | +4.86e-07 | 5.0e-07 | [-5.80e-07, +1.55e-06] | +1.11e-08 | +1.0 |
| H=16 omega=1.9 U=0.01 fp16 shift=on omega rounded rne | RNE | 1 | -6.05e-01 | nan | - | nan | +nan |
| H=16 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE | 1 | -6.42e-01 | nan | - | -2.01e-03 | +nan |
| H=16 omega=1.9 U=0.01 fp16 shift=on sigma rounded rne | RNE | 1 | -6.05e-01 | nan | - | nan | +nan |
| H=16 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE | 1 | -6.43e-01 | nan | - | -6.04e-03 | +nan |
| H=16 omega=1.9 U=0.01 fp16 shift=on omega rounded sr | SR | 16 | -6.09e-01 | 6.0e-04 | [-6.10e-01, -6.08e-01] | nan | +nan |
| H=16 omega=1.9 U=0.01 fp16 shift=on omega int36 sr | SR | 16 | +3.92e-03 | 3.0e-03 | [-2.43e-03, +1.03e-02] | -2.01e-03 | +2.0 |
| H=16 omega=1.9 U=0.01 fp16 shift=on sigma rounded sr | SR | 16 | -6.11e-01 | 7.0e-04 | [-6.12e-01, -6.09e-01] | nan | +nan |
| H=16 omega=1.9 U=0.01 fp16 shift=on sigma int36 sr | SR | 16 | -5.95e-03 | 3.6e-03 | [-1.36e-02, +1.68e-03] | -6.04e-03 | +0.0 |
| H=16 omega=1.9 U=0.01 bf16 shift=on omega rounded rne | RNE | 1 | -9.32e-01 | nan | - | nan | +nan |
| H=16 omega=1.9 U=0.01 bf16 shift=on omega int36 rne | RNE | 1 | -9.56e-01 | nan | - | -1.58e-02 | +nan |
| H=16 omega=1.9 U=0.01 bf16 shift=on sigma rounded rne | RNE | 1 | -9.34e-01 | nan | - | nan | +nan |
| H=16 omega=1.9 U=0.01 bf16 shift=on sigma int36 rne | RNE | 1 | -9.56e-01 | nan | - | -9.30e-04 | +nan |
| H=16 omega=1.9 U=0.01 bf16 shift=on omega rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=16 omega=1.9 U=0.01 bf16 shift=on omega int36 sr | SR | 16 | +2.27e-02 | 2.9e-02 | [-3.93e-02, +8.47e-02] | -1.58e-02 | +1.3 |
| H=16 omega=1.9 U=0.01 bf16 shift=on sigma rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=16 omega=1.9 U=0.01 bf16 shift=on sigma int36 sr | SR | 16 | +1.10e-02 | 2.2e-02 | [-3.58e-02, +5.77e-02] | -9.30e-04 | +0.5 |
| H=16 omega=1.9 U=0.01 fp16 shift=off sigma int36 rne | RNE | 1 | -1.00e+00 | nan | - | -6.04e-03 | +nan |
| H=16 omega=1.9 U=0.01 fp16 shift=off sigma int36 sr | SR | 16 | +3.90e-02 | 3.5e-02 | [-3.57e-02, +1.14e-01] | -6.04e-03 | +1.3 |
| H=16 omega=1.99 U=0.01 fp32 shift=on omega int36 rne | RNE | 1 | +9.42e-04 | nan | - | +9.48e-07 | +nan |
| H=16 omega=1.99 U=0.01 fp32 shift=on sigma int36 rne | RNE | 1 | +9.52e-04 | nan | - | +1.18e-08 | +nan |
| H=16 omega=1.99 U=0.01 fp32 shift=on omega int36 sr | SR | 16 | -1.68e-06 | 1.2e-06 | [-4.23e-06, +8.67e-07] | +9.48e-07 | -2.2 |
| H=16 omega=1.99 U=0.01 fp32 shift=on sigma int36 sr | SR | 16 | -4.77e-07 | 1.0e-06 | [-2.69e-06, +1.74e-06] | +1.18e-08 | -0.5 |
| H=16 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE | 1 | -9.46e-01 | nan | - | +1.86e-02 | +nan |
| H=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE | 1 | -9.46e-01 | nan | - | -5.70e-03 | +nan |
| H=16 omega=1.99 U=0.01 fp16 shift=on omega int36 sr | SR | 16 | +2.13e-02 | 7.7e-03 | [+4.90e-03, +3.78e-02] | +1.86e-02 | +0.4 |
| H=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 sr | SR | 16 | -9.93e-03 | 7.1e-03 | [-2.50e-02, +5.09e-03] | -5.70e-03 | -0.6 |
| H=16 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE | 1 | -9.94e-01 | nan | - | +2.81e-01 | +nan |
| H=16 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE | 1 | -9.93e-01 | nan | - | -1.44e-03 | +nan |
| H=16 omega=1.99 U=0.01 bf16 shift=on omega int36 sr | SR | 16 | +3.64e-01 | 1.2e-01 | [+1.18e-01, +6.11e-01] | +2.81e-01 | +0.7 |
| H=16 omega=1.99 U=0.01 bf16 shift=on sigma int36 sr | SR | 16 | -6.81e-02 | 4.5e-02 | [-1.64e-01, +2.80e-02] | -1.44e-03 | -1.5 |
| H=32 omega=1.5 U=0.01 fp32 shift=on omega rounded rne | RNE | 1 | -3.92e-05 | nan | - | nan | +nan |
| H=32 omega=1.5 U=0.01 fp32 shift=on omega int36 rne | RNE | 1 | -2.01e-04 | nan | - | -1.07e-08 | +nan |
| H=32 omega=1.5 U=0.01 fp32 shift=on sigma rounded rne | RNE | 1 | -3.75e-05 | nan | - | nan | +nan |
| H=32 omega=1.5 U=0.01 fp32 shift=on sigma int36 rne | RNE | 1 | -2.07e-04 | nan | - | -1.07e-08 | +nan |
| H=32 omega=1.5 U=0.01 fp32 shift=on omega rounded sr | SR | 16 | +2.11e-05 | 1.6e-07 | [+2.08e-05, +2.15e-05] | nan | +nan |
| H=32 omega=1.5 U=0.01 fp32 shift=on omega int36 sr | SR | 16 | +2.45e-07 | 2.1e-07 | [-2.03e-07, +6.92e-07] | -1.07e-08 | +1.2 |
| H=32 omega=1.5 U=0.01 fp32 shift=on sigma rounded sr | SR | 16 | +2.13e-05 | 1.9e-07 | [+2.09e-05, +2.17e-05] | nan | +nan |
| H=32 omega=1.5 U=0.01 fp32 shift=on sigma int36 sr | SR | 16 | +7.81e-08 | 1.8e-07 | [-2.96e-07, +4.52e-07] | -1.07e-08 | +0.5 |
| H=32 omega=1.5 U=0.01 fp16 shift=on omega rounded rne | RNE | 1 | -6.18e-01 | nan | - | nan | +nan |
| H=32 omega=1.5 U=0.01 fp16 shift=on omega int36 rne | RNE | 1 | -2.67e-01 | nan | - | -2.65e-03 | +nan |
| H=32 omega=1.5 U=0.01 fp16 shift=on sigma rounded rne | RNE | 1 | -6.18e-01 | nan | - | nan | +nan |
| H=32 omega=1.5 U=0.01 fp16 shift=on sigma int36 rne | RNE | 1 | -2.76e-01 | nan | - | -2.65e-03 | +nan |
| H=32 omega=1.5 U=0.01 fp16 shift=on omega rounded sr | SR | 16 | -4.71e-01 | 4.8e-04 | [-4.72e-01, -4.70e-01] | nan | +nan |
| H=32 omega=1.5 U=0.01 fp16 shift=on omega int36 sr | SR | 16 | -1.01e-03 | 1.8e-03 | [-4.84e-03, +2.82e-03] | -2.65e-03 | +0.9 |
| H=32 omega=1.5 U=0.01 fp16 shift=on sigma rounded sr | SR | 16 | -4.71e-01 | 7.3e-04 | [-4.73e-01, -4.69e-01] | nan | +nan |
| H=32 omega=1.5 U=0.01 fp16 shift=on sigma int36 sr | SR | 16 | -3.27e-03 | 1.6e-03 | [-6.76e-03, +2.18e-04] | -2.65e-03 | -0.4 |
| H=32 omega=1.5 U=0.01 bf16 shift=on omega rounded rne | RNE | 1 | -8.99e-01 | nan | - | nan | +nan |
| H=32 omega=1.5 U=0.01 bf16 shift=on omega int36 rne | RNE | 1 | -9.67e-01 | nan | - | +1.36e-03 | +nan |
| H=32 omega=1.5 U=0.01 bf16 shift=on sigma rounded rne | RNE | 1 | -9.03e-01 | nan | - | nan | +nan |
| H=32 omega=1.5 U=0.01 bf16 shift=on sigma int36 rne | RNE | 1 | -9.67e-01 | nan | - | +1.36e-03 | +nan |
| H=32 omega=1.5 U=0.01 bf16 shift=on omega rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=32 omega=1.5 U=0.01 bf16 shift=on omega int36 sr | SR | 16 | -1.09e-02 | 1.1e-02 | [-3.39e-02, +1.21e-02] | +1.36e-03 | -1.1 |
| H=32 omega=1.5 U=0.01 bf16 shift=on sigma rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=32 omega=1.5 U=0.01 bf16 shift=on sigma int36 sr | SR | 16 | +2.27e-03 | 1.1e-02 | [-2.06e-02, +2.52e-02] | +1.36e-03 | +0.1 |
| H=32 omega=1.5 U=0.01 fp16 shift=off sigma int36 rne | RNE | 1 | -1.00e+00 | nan | - | -2.65e-03 | +nan |
| H=32 omega=1.5 U=0.01 fp16 shift=off sigma int36 sr | SR | 16 | +1.61e-02 | 1.5e-02 | [-1.58e-02, +4.80e-02] | -2.65e-03 | +1.3 |
| H=32 omega=1.9 U=0.01 fp32 shift=on omega rounded rne | RNE | 1 | +4.09e-04 | nan | - | nan | +nan |
| H=32 omega=1.9 U=0.01 fp32 shift=on omega int36 rne | RNE | 1 | -2.54e-04 | nan | - | -2.25e-07 | +nan |
| H=32 omega=1.9 U=0.01 fp32 shift=on sigma rounded rne | RNE | 1 | +4.10e-04 | nan | - | nan | +nan |
| H=32 omega=1.9 U=0.01 fp32 shift=on sigma int36 rne | RNE | 1 | -2.38e-04 | nan | - | +1.11e-08 | +nan |
| H=32 omega=1.9 U=0.01 fp32 shift=on omega rounded sr | SR | 16 | +1.72e-04 | 5.7e-07 | [+1.70e-04, +1.73e-04] | nan | +nan |
| H=32 omega=1.9 U=0.01 fp32 shift=on omega int36 sr | SR | 16 | -8.14e-07 | 4.5e-07 | [-1.76e-06, +1.36e-07] | -2.25e-07 | -1.3 |
| H=32 omega=1.9 U=0.01 fp32 shift=on sigma rounded sr | SR | 16 | +1.71e-04 | 4.6e-07 | [+1.70e-04, +1.72e-04] | nan | +nan |
| H=32 omega=1.9 U=0.01 fp32 shift=on sigma int36 sr | SR | 16 | +4.89e-08 | 5.6e-07 | [-1.14e-06, +1.24e-06] | +1.11e-08 | +0.1 |
| H=32 omega=1.9 U=0.01 fp16 shift=on omega rounded rne | RNE | 1 | -8.88e-01 | nan | - | nan | +nan |
| H=32 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE | 1 | -8.97e-01 | nan | - | +4.17e-02 | +nan |
| H=32 omega=1.9 U=0.01 fp16 shift=on sigma rounded rne | RNE | 1 | -8.88e-01 | nan | - | nan | +nan |
| H=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE | 1 | -8.97e-01 | nan | - | +3.75e-02 | +nan |
| H=32 omega=1.9 U=0.01 fp16 shift=on omega rounded sr | SR | 16 | -8.61e-01 | 1.4e-04 | [-8.61e-01, -8.60e-01] | nan | +nan |
| H=32 omega=1.9 U=0.01 fp16 shift=on omega int36 sr | SR | 16 | +3.91e-02 | 5.3e-03 | [+2.77e-02, +5.04e-02] | +4.17e-02 | -0.5 |
| H=32 omega=1.9 U=0.01 fp16 shift=on sigma rounded sr | SR | 16 | -8.61e-01 | 1.6e-04 | [-8.61e-01, -8.60e-01] | nan | +nan |
| H=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 sr | SR | 16 | +3.69e-02 | 5.9e-03 | [+2.44e-02, +4.94e-02] | +3.75e-02 | -0.1 |
| H=32 omega=1.9 U=0.01 bf16 shift=on omega rounded rne | RNE | 1 | -9.84e-01 | nan | - | nan | +nan |
| H=32 omega=1.9 U=0.01 bf16 shift=on omega int36 rne | RNE | 1 | -9.88e-01 | nan | - | -1.58e-02 | +nan |
| H=32 omega=1.9 U=0.01 bf16 shift=on sigma rounded rne | RNE | 1 | -9.83e-01 | nan | - | nan | +nan |
| H=32 omega=1.9 U=0.01 bf16 shift=on sigma int36 rne | RNE | 1 | -9.89e-01 | nan | - | -9.30e-04 | +nan |
| H=32 omega=1.9 U=0.01 bf16 shift=on omega rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=32 omega=1.9 U=0.01 bf16 shift=on omega int36 sr | SR | 16 | +1.59e-02 | 4.1e-02 | [-7.25e-02, +1.04e-01] | -1.58e-02 | +0.8 |
| H=32 omega=1.9 U=0.01 bf16 shift=on sigma rounded sr | SR | 16 | nan | nan | - | nan | +nan |
| H=32 omega=1.9 U=0.01 bf16 shift=on sigma int36 sr | SR | 16 | +1.69e-03 | 3.6e-02 | [-7.42e-02, +7.76e-02] | -9.30e-04 | +0.1 |
| H=32 omega=1.9 U=0.01 fp16 shift=off sigma int36 rne | RNE | 1 | -1.00e+00 | nan | - | +3.75e-02 | +nan |
| H=32 omega=1.9 U=0.01 fp16 shift=off sigma int36 sr | SR | 16 | +8.09e-02 | 3.9e-02 | [-2.13e-03, +1.64e-01] | +3.75e-02 | +1.1 |
| H=32 omega=1.99 U=0.01 fp32 shift=on omega int36 rne | RNE | 1 | +6.78e-03 | nan | - | +9.48e-07 | +nan |
| H=32 omega=1.99 U=0.01 fp32 shift=on sigma int36 rne | RNE | 1 | +5.25e-03 | nan | - | +1.18e-08 | +nan |
| H=32 omega=1.99 U=0.01 fp32 shift=on omega int36 sr | SR | 16 | +3.93e-06 | 1.8e-06 | [+1.30e-07, +7.72e-06] | +9.48e-07 | +1.7 |
| H=32 omega=1.99 U=0.01 fp32 shift=on sigma int36 sr | SR | 16 | -2.75e-07 | 1.7e-06 | [-3.82e-06, +3.27e-06] | +1.18e-08 | -0.2 |
| H=32 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE | 1 | -9.89e-01 | nan | - | +3.15e-02 | +nan |
| H=32 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE | 1 | -9.89e-01 | nan | - | +6.89e-03 | +nan |
| H=32 omega=1.99 U=0.01 fp16 shift=on omega int36 sr | SR | 16 | +3.12e-02 | 1.5e-02 | [-1.38e-03, +6.37e-02] | +3.15e-02 | -0.0 |
| H=32 omega=1.99 U=0.01 fp16 shift=on sigma int36 sr | SR | 16 | +3.24e-02 | 1.9e-02 | [-7.20e-03, +7.20e-02] | +6.89e-03 | +1.4 |
| H=32 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE | 1 | -9.98e-01 | nan | - | +2.81e-01 | +nan |
| H=32 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE | 1 | -9.98e-01 | nan | - | -1.44e-03 | +nan |
| H=32 omega=1.99 U=0.01 bf16 shift=on omega int36 sr | SR | 16 | +3.68e-01 | 2.3e-01 | [-1.19e-01, +8.55e-01] | +2.81e-01 | +0.4 |
| H=32 omega=1.99 U=0.01 bf16 shift=on sigma int36 sr | SR | 16 | nan | nan | - | -1.44e-03 | +nan |

## poiseuille U (uc)

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| H=16 omega=1.9 U=0.001 fp16 shift=on sigma int36 rne | RNE | 1 | +2.91e-01 | nan | - | -4.72e-02 | +nan |
| H=16 omega=1.9 U=0.001 fp16 shift=on sigma int36 sr | SR | 16 | -4.60e-02 | 3.3e-03 | [-5.29e-02, -3.90e-02] | -4.72e-02 | +0.4 |
| H=16 omega=1.9 U=0.001 bf16 shift=on sigma int36 rne | RNE | 1 | -9.45e-01 | nan | - | +1.32e-03 | +nan |
| H=16 omega=1.9 U=0.001 bf16 shift=on sigma int36 sr | SR | 16 | +3.98e-02 | 3.0e-02 | [-2.33e-02, +1.03e-01] | +1.32e-03 | +1.3 |
| H=16 omega=1.9 U=0.003 fp16 shift=on sigma int36 rne | RNE | 1 | -6.99e-01 | nan | - | +2.14e-02 | +nan |
| H=16 omega=1.9 U=0.003 fp16 shift=on sigma int36 sr | SR | 16 | +2.69e-02 | 1.8e-03 | [+2.31e-02, +3.06e-02] | +2.14e-02 | +3.1 |
| H=16 omega=1.9 U=0.003 bf16 shift=on sigma int36 rne | RNE | 1 | -9.62e-01 | nan | - | -2.29e-03 | +nan |
| H=16 omega=1.9 U=0.003 bf16 shift=on sigma int36 sr | SR | 16 | +8.37e-03 | 1.8e-02 | [-3.09e-02, +4.76e-02] | -2.29e-03 | +0.6 |
| H=16 omega=1.9 U=0.03 fp16 shift=on sigma int36 rne | RNE | 1 | -5.20e-01 | nan | - | +1.21e-03 | +nan |
| H=16 omega=1.9 U=0.03 fp16 shift=on sigma int36 sr | SR | 16 | +1.31e-03 | 2.6e-03 | [-4.24e-03, +6.86e-03] | +1.21e-03 | +0.0 |
| H=16 omega=1.9 U=0.03 bf16 shift=on sigma int36 rne | RNE | 1 | +4.53e+00 | nan | - | -2.35e-03 | +nan |
| H=16 omega=1.9 U=0.03 bf16 shift=on sigma int36 sr | SR | 16 | -1.74e-02 | 2.2e-02 | [-6.36e-02, +2.88e-02] | -2.35e-03 | -0.7 |
| H=16 omega=1.9 U=0.1 fp16 shift=on sigma int36 rne | RNE | 1 | -4.06e-01 | nan | - | +4.83e-04 | +nan |
| H=16 omega=1.9 U=0.1 fp16 shift=on sigma int36 sr | SR | 16 | +1.67e-03 | 2.6e-03 | [-3.96e-03, +7.30e-03] | +4.83e-04 | +0.4 |
| H=16 omega=1.9 U=0.1 bf16 shift=on sigma int36 rne | RNE | 1 | -9.08e-01 | nan | - | -3.61e-03 | +nan |
| H=16 omega=1.9 U=0.1 bf16 shift=on sigma int36 sr | SR | 16 | +3.51e-02 | 2.7e-02 | [-2.18e-02, +9.19e-02] | -3.61e-03 | +1.5 |
| H=16 omega=1.9 U=0.001 fp16 shift=on sigma int36 rne s=8 | RNE | 1 | -4.57e-01 | nan | - | +7.28e-04 | +nan |
| H=16 omega=1.9 U=0.001 fp16 shift=on sigma int36 sr s=8 | SR | 16 | +3.66e-03 | 3.5e-03 | [-3.70e-03, +1.10e-02] | +7.28e-04 | +0.8 |
| H=16 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne s=8 | RNE | 1 | -6.44e-01 | nan | - | +5.00e-04 | +nan |
| H=16 omega=1.9 U=0.01 fp16 shift=on sigma int36 sr s=8 | SR | 16 | -1.25e-03 | 3.5e-03 | [-8.69e-03, +6.19e-03] | +5.00e-04 | -0.5 |
| H=16 omega=1.9 U=0.1 fp16 shift=on sigma int36 rne s=8 | RNE | 1 | -4.08e-01 | nan | - | +4.83e-04 | +nan |
| H=16 omega=1.9 U=0.1 fp16 shift=on sigma int36 sr s=8 | SR | 16 | +3.25e-03 | 3.4e-03 | [-4.05e-03, +1.06e-02] | +4.83e-04 | +0.8 |
| H=16 omega=1.99 U=0.001 fp16 shift=on sigma int36 rne | RNE | 1 | -1.00e+00 | nan | - | +6.89e-03 | +nan |
| H=16 omega=1.99 U=0.001 fp16 shift=on sigma int36 sr | SR | 16 | -1.01e-03 | 7.2e-03 | [-1.63e-02, +1.43e-02] | +6.89e-03 | -1.1 |
| H=16 omega=1.99 U=0.001 bf16 shift=on sigma int36 rne | RNE | 1 | -9.94e-01 | nan | - | -6.78e-04 | +nan |
| H=16 omega=1.99 U=0.001 bf16 shift=on sigma int36 sr | SR | 16 | -5.27e-02 | 6.0e-02 | [-1.81e-01, +7.53e-02] | -6.78e-04 | -0.9 |
| H=16 omega=1.99 U=0.003 fp16 shift=on sigma int36 rne | RNE | 1 | -9.63e-01 | nan | - | +6.89e-03 | +nan |
| H=16 omega=1.99 U=0.003 fp16 shift=on sigma int36 sr | SR | 16 | +3.85e-03 | 9.8e-03 | [-1.71e-02, +2.48e-02] | +6.89e-03 | -0.3 |
| H=16 omega=1.99 U=0.003 bf16 shift=on sigma int36 rne | RNE | 1 | -9.94e-01 | nan | - | +6.55e-04 | +nan |
| H=16 omega=1.99 U=0.003 bf16 shift=on sigma int36 sr | SR | 16 | -2.20e-02 | 5.4e-02 | [-1.37e-01, +9.32e-02] | +6.55e-04 | -0.4 |
| H=16 omega=1.99 U=0.03 fp16 shift=on sigma int36 rne | RNE | 1 | -9.72e-01 | nan | - | -5.70e-03 | +nan |
| H=16 omega=1.99 U=0.03 fp16 shift=on sigma int36 sr | SR | 16 | -1.43e-02 | 1.1e-02 | [-3.85e-02, +9.95e-03] | -5.70e-03 | -0.8 |
| H=16 omega=1.99 U=0.03 bf16 shift=on sigma int36 rne | RNE | 1 | -9.93e-01 | nan | - | -1.46e-03 | +nan |
| H=16 omega=1.99 U=0.03 bf16 shift=on sigma int36 sr | SR | 16 | -5.08e-02 | 7.8e-02 | [-2.18e-01, +1.16e-01] | -1.46e-03 | -0.6 |
| H=16 omega=1.99 U=0.1 fp16 shift=on sigma int36 rne | RNE | 1 | -9.64e-01 | nan | - | -5.70e-03 | +nan |
| H=16 omega=1.99 U=0.1 fp16 shift=on sigma int36 sr | SR | 16 | -4.66e-05 | 8.0e-03 | [-1.70e-02, +1.69e-02] | -5.70e-03 | +0.7 |
| H=16 omega=1.99 U=0.1 bf16 shift=on sigma int36 rne | RNE | 1 | -9.95e-01 | nan | - | +1.07e-03 | +nan |
| H=16 omega=1.99 U=0.1 bf16 shift=on sigma int36 sr | SR | 16 | nan | nan | - | +1.07e-03 | +nan |
| H=16 omega=1.99 U=0.001 fp16 shift=on sigma int36 rne s=8 | RNE | 1 | -1.00e+00 | nan | - | +3.49e-03 | +nan |
| H=16 omega=1.99 U=0.001 fp16 shift=on sigma int36 sr s=8 | SR | 16 | +3.87e-04 | 7.2e-03 | [-1.49e-02, +1.57e-02] | +3.49e-03 | -0.4 |
| H=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne s=8 | RNE | 1 | -9.56e-01 | nan | - | +4.25e-04 | +nan |
| H=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 sr s=8 | SR | 16 | -1.04e-02 | 7.0e-03 | [-2.53e-02, +4.60e-03] | +4.25e-04 | -1.5 |
| H=16 omega=1.99 U=0.1 fp16 shift=on sigma int36 rne s=8 | RNE | 1 | -9.61e-01 | nan | - | -8.79e-05 | +nan |
| H=16 omega=1.99 U=0.1 fp16 shift=on sigma int36 sr s=8 | SR | 16 | -4.23e-03 | 8.3e-03 | [-2.20e-02, +1.35e-02] | -8.79e-05 | -0.5 |

## replicas sweep: shear N=32 omega=1.9

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| shear N=32 omega=1.9 U=0.01 fp32 shift=on omega rounded rne | RNE iid | 16 | -5.16e-05 | 3.5e-07 | [-5.24e-05, -5.09e-05] | -4.13e-05 | -29.8 |
| shear N=32 omega=1.9 U=0.01 fp32 shift=on omega int36 rne | RNE iid | 16 | +1.62e-06 | 3.9e-07 | [+7.94e-07, +2.46e-06] | +2.51e-07 | +3.5 |
| shear N=32 omega=1.9 U=0.01 fp32 shift=on sigma rounded rne | RNE iid | 16 | -5.26e-05 | 3.6e-07 | [-5.33e-05, -5.18e-05] | -4.16e-05 | -30.9 |
| shear N=32 omega=1.9 U=0.01 fp32 shift=on sigma int36 rne | RNE iid | 16 | +8.80e-07 | 3.2e-07 | [+1.89e-07, +1.57e-06] | +1.57e-08 | +2.7 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=on omega rounded rne | RNE iid | 16 | +1.36e+00 | 2.5e-03 | [+1.35e+00, +1.36e+00] | +1.36e+00 | -0.8 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -1.71e-01 | 4.0e-03 | [-1.79e-01, -1.62e-01] | -4.11e-03 | -41.9 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=on sigma rounded rne | RNE iid | 16 | +1.35e+00 | 2.4e-03 | [+1.35e+00, +1.36e+00] | +1.36e+00 | -4.2 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | -1.69e-01 | 4.4e-03 | [-1.79e-01, -1.60e-01] | -2.57e-04 | -38.2 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=off sigma int36 rne | RNE iid | 16 | +5.74e-02 | 6.0e-02 | [-7.11e-02, +1.86e-01] | -2.57e-04 | +1.0 |
| shear N=32 omega=1.9 U=0.01 bf16 shift=on omega rounded rne | RNE iid | 0 | nan | nan | - | -1.09e+01 | +nan |
| shear N=32 omega=1.9 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -9.67e-01 | 7.7e-02 | [-1.13e+00, -8.03e-01] | +1.65e-02 | -12.7 |
| shear N=32 omega=1.9 U=0.01 bf16 shift=on sigma rounded rne | RNE iid | 0 | nan | nan | - | -1.09e+01 | +nan |
| shear N=32 omega=1.9 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -7.95e-01 | 8.9e-02 | [-9.84e-01, -6.06e-01] | +1.03e-03 | -9.0 |
| shear N=32 omega=1.9 U=0.01 bf16 shift=off sigma int36 rne | RNE iid | 3 | +3.24e-01 | 8.8e-01 | [-3.47e+00, +4.12e+00] | +1.03e-03 | +0.4 |

## replicas sweep: tgv N=32 omega=1.9

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| tgv N=32 omega=1.9 U=0.01 fp32 shift=on omega rounded rne | RNE iid | 16 | -2.72e-05 | 3.3e-08 | [-2.73e-05, -2.71e-05] | -2.05e-05 | -201.2 |
| tgv N=32 omega=1.9 U=0.01 fp32 shift=on omega int36 rne | RNE iid | 16 | -8.16e-06 | 3.8e-08 | [-8.24e-06, -8.07e-06] | +2.51e-07 | -221.7 |
| tgv N=32 omega=1.9 U=0.01 fp32 shift=on sigma rounded rne | RNE iid | 16 | -2.74e-05 | 3.5e-08 | [-2.75e-05, -2.73e-05] | -2.08e-05 | -191.0 |
| tgv N=32 omega=1.9 U=0.01 fp32 shift=on sigma int36 rne | RNE iid | 16 | -8.34e-06 | 5.4e-08 | [-8.46e-06, -8.23e-06] | +1.57e-08 | -155.6 |
| tgv N=32 omega=1.9 U=0.01 fp16 shift=on omega rounded rne | RNE iid | 16 | +6.75e-01 | 4.0e-04 | [+6.74e-01, +6.76e-01] | +6.78e-01 | -7.3 |
| tgv N=32 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -1.23e-02 | 3.2e-04 | [-1.29e-02, -1.16e-02] | -4.11e-03 | -25.6 |
| tgv N=32 omega=1.9 U=0.01 fp16 shift=on sigma rounded rne | RNE iid | 16 | +6.79e-01 | 2.5e-04 | [+6.78e-01, +6.79e-01] | +6.81e-01 | -9.8 |
| tgv N=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | -8.56e-03 | 4.0e-04 | [-9.42e-03, -7.70e-03] | -2.57e-04 | -20.6 |
| tgv N=32 omega=1.9 U=0.01 fp16 shift=off sigma int36 rne | RNE iid | 16 | -1.37e-01 | 5.6e-02 | [-2.56e-01, -1.76e-02] | -2.57e-04 | -2.4 |
| tgv N=32 omega=1.9 U=0.01 bf16 shift=on omega rounded rne | RNE iid | 0 | nan | nan | - | -5.42e+00 | +nan |
| tgv N=32 omega=1.9 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -1.64e-01 | 8.4e-03 | [-1.82e-01, -1.46e-01] | +1.65e-02 | -21.5 |
| tgv N=32 omega=1.9 U=0.01 bf16 shift=on sigma rounded rne | RNE iid | 0 | nan | nan | - | -5.44e+00 | +nan |
| tgv N=32 omega=1.9 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -1.82e-01 | 6.2e-03 | [-1.95e-01, -1.69e-01] | +1.03e-03 | -29.4 |
| tgv N=32 omega=1.9 U=0.01 bf16 shift=off sigma int36 rne | RNE iid | 16 | -1.45e+00 | 8.9e-02 | [-1.64e+00, -1.26e+00] | +1.03e-03 | -16.3 |

## replicas sweep: shear N=16 omega=1.99

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| shear N=16 omega=1.99 U=0.01 fp32 shift=on omega int36 rne | RNE iid | 16 | -1.30e-05 | 7.2e-07 | [-1.45e-05, -1.15e-05] | -9.58e-07 | -16.7 |
| shear N=16 omega=1.99 U=0.01 fp32 shift=on sigma int36 rne | RNE iid | 16 | -1.05e-05 | 8.8e-07 | [-1.23e-05, -8.60e-06] | -2.24e-08 | -11.9 |
| shear N=16 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 64 | -1.41e-01 | 4.5e-02 | [-2.31e-01, -5.08e-02] | -2.36e-02 | -2.6 |
| shear N=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 64 | -6.03e-02 | 3.3e-02 | [-1.26e-01, +5.71e-03] | +2.15e-04 | -1.8 |
| shear N=16 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 63 | -9.11e-01 | 3.9e-02 | [-9.90e-01, -8.32e-01] | -2.20e-01 | -17.5 |
| shear N=16 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 63 | -8.88e-01 | 3.0e-02 | [-9.48e-01, -8.27e-01] | +9.81e-04 | -29.3 |

## replicas dense full

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| shear N=32 omega=1.5 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | +7.95e-03 | 7.8e-04 | [+6.29e-03, +9.60e-03] | +0.00e+00 | +10.2 |
| shear N=32 omega=1.5 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | +5.09e-03 | 9.1e-04 | [+3.15e-03, +7.03e-03] | +0.00e+00 | +5.6 |
| shear N=32 omega=1.5 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -7.64e-01 | 2.3e-02 | [-8.13e-01, -7.15e-01] | +0.00e+00 | -33.3 |
| shear N=32 omega=1.5 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -7.82e-01 | 2.3e-02 | [-8.31e-01, -7.34e-01] | +0.00e+00 | -34.4 |
| shear N=32 omega=1.7 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -2.60e-02 | 1.5e-03 | [-2.92e-02, -2.27e-02] | -7.66e-04 | -16.5 |
| shear N=32 omega=1.7 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | -2.45e-02 | 1.8e-03 | [-2.84e-02, -2.06e-02] | +1.91e-04 | -13.5 |
| shear N=32 omega=1.7 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -8.12e-01 | 1.8e-02 | [-8.51e-01, -7.73e-01] | -1.22e-02 | -43.7 |
| shear N=32 omega=1.7 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -8.12e-01 | 1.5e-02 | [-8.42e-01, -7.81e-01] | +3.06e-03 | -56.0 |
| shear N=32 omega=1.8 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -4.42e-02 | 3.2e-03 | [-5.10e-02, -3.75e-02] | +1.09e-03 | -14.3 |
| shear N=32 omega=1.8 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | -4.42e-02 | 2.0e-03 | [-4.85e-02, -3.98e-02] | -2.71e-04 | -21.7 |
| shear N=32 omega=1.8 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -7.82e-01 | 2.2e-02 | [-8.29e-01, -7.35e-01] | +1.74e-02 | -36.2 |
| shear N=32 omega=1.8 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -7.93e-01 | 2.6e-02 | [-8.49e-01, -7.37e-01] | +1.09e-03 | -30.3 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -1.69e-01 | 3.9e-03 | [-1.78e-01, -1.61e-01] | -4.11e-03 | -42.9 |
| shear N=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | -1.67e-01 | 3.3e-03 | [-1.74e-01, -1.60e-01] | -2.57e-04 | -49.8 |
| shear N=32 omega=1.9 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -9.23e-01 | 8.6e-02 | [-1.11e+00, -7.40e-01] | +1.65e-02 | -11.0 |
| shear N=32 omega=1.9 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -8.05e-01 | 9.7e-02 | [-1.01e+00, -5.97e-01] | +1.03e-03 | -8.3 |
| shear N=32 omega=1.95 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -4.53e-01 | 6.4e-02 | [-5.88e-01, -3.17e-01] | -4.01e-03 | -7.1 |
| shear N=32 omega=1.95 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | -5.14e-01 | 6.3e-02 | [-6.47e-01, -3.80e-01] | -2.50e-04 | -8.2 |
| shear N=32 omega=1.95 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -1.04e+00 | 4.2e-02 | [-1.13e+00, -9.50e-01] | -6.40e-02 | -23.1 |
| shear N=32 omega=1.95 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -1.07e+00 | 1.3e-02 | [-1.09e+00, -1.04e+00] | +1.00e-03 | -82.6 |
| shear N=32 omega=1.98 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -1.50e-01 | 1.5e-01 | [-4.64e-01, +1.65e-01] | -2.37e-02 | -0.9 |
| shear N=32 omega=1.98 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | +1.39e-02 | 1.5e-01 | [-3.16e-01, +3.43e-01] | +2.16e-04 | +0.1 |
| shear N=32 omega=1.98 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -1.06e+00 | 1.1e-02 | [-1.09e+00, -1.04e+00] | +1.74e-01 | -116.5 |
| shear N=32 omega=1.98 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -1.06e+00 | 1.0e-02 | [-1.08e+00, -1.04e+00] | +9.86e-04 | -106.1 |
| shear N=32 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -2.91e-01 | 2.9e-01 | [-9.17e-01, +3.34e-01] | -2.36e-02 | -0.9 |
| shear N=32 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | +4.25e-01 | 3.3e-01 | [-2.87e-01, +1.14e+00] | +2.15e-04 | +1.3 |
| shear N=32 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -9.22e-01 | 7.5e-02 | [-1.08e+00, -7.61e-01] | -2.20e-01 | -9.3 |
| shear N=32 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -9.88e-01 | 2.8e-02 | [-1.05e+00, -9.29e-01] | +9.81e-04 | -35.8 |
| shear N=32 omega=1.995 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -5.31e-01 | 1.5e-01 | [-8.44e-01, -2.19e-01] | -2.35e-02 | -3.5 |
| shear N=32 omega=1.995 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 15 | -4.35e-01 | 1.5e-01 | [-7.80e-01, -9.07e-02] | +2.14e-04 | -2.8 |
| shear N=32 omega=1.995 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -1.05e+00 | 1.0e-02 | [-1.07e+00, -1.02e+00] | +5.65e-01 | -155.8 |
| shear N=32 omega=1.995 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -9.80e-01 | 4.3e-02 | [-1.07e+00, -8.89e-01] | +9.79e-04 | -22.9 |
| shear N=16 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 16 | -2.87e-01 | 1.2e-01 | [-5.43e-01, -3.19e-02] | -2.36e-02 | -2.2 |
| shear N=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 16 | -6.57e-02 | 4.7e-02 | [-1.66e-01, +3.46e-02] | +2.15e-04 | -1.4 |
| shear N=16 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -8.50e-01 | 6.4e-02 | [-9.86e-01, -7.13e-01] | -2.20e-01 | -9.8 |
| shear N=16 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 16 | -9.17e-01 | 7.9e-02 | [-1.08e+00, -7.50e-01] | +9.81e-04 | -11.7 |
| shear N=64 omega=1.99 U=0.01 fp16 shift=on omega int36 rne | RNE iid | 12 | +1.59e-04 | 5.1e-01 | [-1.14e+00, +1.14e+00] | -2.36e-02 | +0.0 |
| shear N=64 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne | RNE iid | 11 | -6.76e-01 | 7.5e-01 | [-2.36e+00, +1.01e+00] | +2.15e-04 | -0.9 |
| shear N=64 omega=1.99 U=0.01 bf16 shift=on omega int36 rne | RNE iid | 16 | -6.59e-01 | 2.3e-01 | [-1.14e+00, -1.76e-01] | -2.20e-01 | -1.9 |
| shear N=64 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne | RNE iid | 15 | -1.13e-01 | 4.9e-01 | [-1.21e+00, +9.88e-01] | +9.81e-04 | -0.2 |
| shear N=32 omega=1.99 U=0.005 fp16 shift=on omega int36 rne | RNE iid | 16 | -1.63e+00 | 3.6e-01 | [-2.40e+00, -8.74e-01] | -2.36e-02 | -4.5 |
| shear N=32 omega=1.99 U=0.005 fp16 shift=on sigma int36 rne | RNE iid | 16 | -1.66e+00 | 3.8e-01 | [-2.46e+00, -8.49e-01] | +2.15e-04 | -4.4 |
| shear N=32 omega=1.99 U=0.005 bf16 shift=on omega int36 rne | RNE iid | 13 | -5.67e-01 | 2.0e-01 | [-1.02e+00, -1.15e-01] | -2.20e-01 | -1.7 |
| shear N=32 omega=1.99 U=0.005 bf16 shift=on sigma int36 rne | RNE iid | 11 | -6.47e-01 | 1.5e-01 | [-9.81e-01, -3.13e-01] | +9.81e-04 | -4.3 |
| shear N=32 omega=1.99 U=0.02 fp16 shift=on omega int36 rne | RNE iid | 16 | -9.72e-01 | 1.9e-01 | [-1.38e+00, -5.62e-01] | -2.36e-02 | -4.9 |
| shear N=32 omega=1.99 U=0.02 fp16 shift=on sigma int36 rne | RNE iid | 16 | -5.16e-01 | 2.2e-01 | [-9.75e-01, -5.75e-02] | +2.15e-04 | -2.4 |
| shear N=32 omega=1.99 U=0.02 bf16 shift=on omega int36 rne | RNE iid | 16 | -1.86e-01 | 1.6e-01 | [-5.26e-01, +1.53e-01] | -2.20e-01 | +0.2 |
| shear N=32 omega=1.99 U=0.02 bf16 shift=on sigma int36 rne | RNE iid | 14 | +4.08e-01 | 4.3e-01 | [-5.39e-01, +1.36e+00] | +9.81e-04 | +1.0 |

## replicas dense state

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| shear N=32 omega=1.5 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | -2.41e-04 | 1.6e-04 | [-5.80e-04, +9.76e-05] | +0.00e+00 | -1.5 |
| shear N=32 omega=1.5 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | -1.35e-04 | 1.4e-04 | [-4.35e-04, +1.66e-04] | +0.00e+00 | -1.0 |
| shear N=32 omega=1.5 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +6.73e-04 | 1.8e-03 | [-3.20e-03, +4.54e-03] | +0.00e+00 | +0.4 |
| shear N=32 omega=1.5 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +9.87e-04 | 2.3e-03 | [-3.96e-03, +5.93e-03] | +0.00e+00 | +0.4 |
| shear N=32 omega=1.7 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +9.61e-06 | 2.0e-04 | [-4.19e-04, +4.39e-04] | +0.00e+00 | +0.0 |
| shear N=32 omega=1.7 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +8.26e-05 | 2.1e-04 | [-3.62e-04, +5.28e-04] | +0.00e+00 | +0.4 |
| shear N=32 omega=1.7 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | -6.47e-03 | 2.1e-03 | [-1.08e-02, -2.10e-03] | +0.00e+00 | -3.2 |
| shear N=32 omega=1.7 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | -7.96e-03 | 2.7e-03 | [-1.36e-02, -2.29e-03] | +0.00e+00 | -3.0 |
| shear N=32 omega=1.8 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +1.26e-03 | 2.0e-04 | [+8.34e-04, +1.69e-03] | +0.00e+00 | +6.3 |
| shear N=32 omega=1.8 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +1.28e-03 | 2.7e-04 | [+6.94e-04, +1.86e-03] | +0.00e+00 | +4.7 |
| shear N=32 omega=1.8 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | -4.47e-02 | 3.4e-03 | [-5.19e-02, -3.75e-02] | +0.00e+00 | -13.2 |
| shear N=32 omega=1.8 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | -4.67e-02 | 4.1e-03 | [-5.56e-02, -3.79e-02] | +0.00e+00 | -11.3 |
| shear N=32 omega=1.9 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +6.41e-04 | 2.5e-04 | [+1.12e-04, +1.17e-03] | +0.00e+00 | +2.6 |
| shear N=32 omega=1.9 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +7.07e-04 | 4.7e-04 | [-2.97e-04, +1.71e-03] | +0.00e+00 | +1.5 |
| shear N=32 omega=1.9 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | -2.20e-02 | 4.7e-03 | [-3.21e-02, -1.19e-02] | +0.00e+00 | -4.6 |
| shear N=32 omega=1.9 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | -3.90e-02 | 1.3e-02 | [-6.57e-02, -1.23e-02] | +0.00e+00 | -3.1 |
| shear N=32 omega=1.95 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +1.17e-04 | 5.3e-04 | [-1.01e-03, +1.25e-03] | +0.00e+00 | +0.2 |
| shear N=32 omega=1.95 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +8.35e-04 | 5.6e-04 | [-3.62e-04, +2.03e-03] | +0.00e+00 | +1.5 |
| shear N=32 omega=1.95 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +1.41e-02 | 4.5e-03 | [+4.59e-03, +2.36e-02] | +0.00e+00 | +3.2 |
| shear N=32 omega=1.95 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +1.07e-02 | 4.3e-03 | [+1.62e-03, +1.99e-02] | +0.00e+00 | +2.5 |
| shear N=32 omega=1.98 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | -9.62e-05 | 7.5e-04 | [-1.70e-03, +1.51e-03] | +0.00e+00 | -0.1 |
| shear N=32 omega=1.98 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +7.52e-04 | 9.4e-04 | [-1.25e-03, +2.75e-03] | +0.00e+00 | +0.8 |
| shear N=32 omega=1.98 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +4.08e-02 | 5.5e-03 | [+2.90e-02, +5.26e-02] | +0.00e+00 | +7.4 |
| shear N=32 omega=1.98 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +5.35e-02 | 6.8e-03 | [+3.91e-02, +6.80e-02] | +0.00e+00 | +7.9 |
| shear N=32 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +2.08e-03 | 5.6e-04 | [+8.91e-04, +3.27e-03] | +0.00e+00 | +3.7 |
| shear N=32 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +1.22e-03 | 1.2e-03 | [-1.28e-03, +3.72e-03] | +0.00e+00 | +1.0 |
| shear N=32 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +8.31e-02 | 1.1e-02 | [+6.01e-02, +1.06e-01] | +0.00e+00 | +7.7 |
| shear N=32 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +9.51e-02 | 1.1e-02 | [+7.22e-02, +1.18e-01] | +0.00e+00 | +8.8 |
| shear N=32 omega=1.995 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +3.98e-03 | 2.1e-03 | [-5.16e-04, +8.48e-03] | +0.00e+00 | +1.9 |
| shear N=32 omega=1.995 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +6.61e-03 | 2.3e-03 | [+1.61e-03, +1.16e-02] | +0.00e+00 | +2.8 |
| shear N=32 omega=1.995 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +2.34e-01 | 4.1e-02 | [+1.48e-01, +3.20e-01] | +0.00e+00 | +5.8 |
| shear N=32 omega=1.995 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +2.12e-01 | 4.2e-02 | [+1.22e-01, +3.02e-01] | +0.00e+00 | +5.0 |
| shear N=16 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +1.12e-03 | 5.0e-04 | [+5.19e-05, +2.19e-03] | +0.00e+00 | +2.2 |
| shear N=16 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +8.17e-04 | 6.6e-04 | [-5.93e-04, +2.23e-03] | +0.00e+00 | +1.2 |
| shear N=16 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +2.40e-02 | 7.7e-03 | [+7.52e-03, +4.04e-02] | +0.00e+00 | +3.1 |
| shear N=16 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +2.30e-02 | 4.8e-03 | [+1.26e-02, +3.33e-02] | +0.00e+00 | +4.7 |
| shear N=64 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +5.61e-03 | 1.3e-03 | [+2.86e-03, +8.37e-03] | +0.00e+00 | +4.3 |
| shear N=64 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +7.57e-03 | 1.4e-03 | [+4.57e-03, +1.06e-02] | +0.00e+00 | +5.4 |
| shear N=64 omega=1.99 U=0.01 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +3.30e-01 | 3.8e-02 | [+2.49e-01, +4.11e-01] | +0.00e+00 | +8.7 |
| shear N=64 omega=1.99 U=0.01 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +2.70e-01 | 2.5e-02 | [+2.16e-01, +3.24e-01] | +0.00e+00 | +10.7 |
| shear N=32 omega=1.99 U=0.005 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +2.61e-03 | 1.5e-03 | [-5.40e-04, +5.76e-03] | +0.00e+00 | +1.8 |
| shear N=32 omega=1.99 U=0.005 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | -4.17e-04 | 8.3e-04 | [-2.18e-03, +1.35e-03] | +0.00e+00 | -0.5 |
| shear N=32 omega=1.99 U=0.005 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +7.45e-02 | 6.9e-03 | [+5.99e-02, +8.92e-02] | +0.00e+00 | +10.8 |
| shear N=32 omega=1.99 U=0.005 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +7.90e-02 | 7.4e-03 | [+6.33e-02, +9.47e-02] | +0.00e+00 | +10.7 |
| shear N=32 omega=1.99 U=0.02 fp64 shift=on omega int36 rne store=fp16/rne | RNE iid | 16 | +1.61e-03 | 1.4e-03 | [-1.35e-03, +4.57e-03] | +0.00e+00 | +1.2 |
| shear N=32 omega=1.99 U=0.02 fp64 shift=on sigma int36 rne store=fp16/rne | RNE iid | 16 | +2.71e-03 | 9.1e-04 | [+7.70e-04, +4.65e-03] | +0.00e+00 | +3.0 |
| shear N=32 omega=1.99 U=0.02 fp64 shift=on omega int36 rne store=bf16/rne | RNE iid | 16 | +1.25e-01 | 1.8e-02 | [+8.60e-02, +1.64e-01] | +0.00e+00 | +6.8 |
| shear N=32 omega=1.99 U=0.02 fp64 shift=on sigma int36 rne store=bf16/rne | RNE iid | 16 | +1.19e-01 | 2.2e-02 | [+7.29e-02, +1.65e-01] | +0.00e+00 | +5.5 |

## replicas hardware: shear N=32 omega=1.9

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| shear N=32 omega=1.9 U=0.01 fp16 shift=on sigma int36 rne accum=fp32 | RNE iid | 16 | -8.88e-01 | 2.5e-02 | [-9.42e-01, -8.35e-01] | -2.57e-04 | -35.3 |
| shear N=32 omega=1.9 U=0.01 bf16 shift=on sigma int36 rne accum=fp32 | RNE iid | 16 | -1.02e+00 | 3.6e-03 | [-1.03e+00, -1.01e+00] | +1.03e-03 | -281.4 |

## replicas hardware: shear N=16 omega=1.99

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| shear N=16 omega=1.99 U=0.01 fp16 shift=on sigma int36 rne accum=fp32 | RNE iid | 64 | -6.26e-01 | 3.2e-02 | [-6.91e-01, -5.61e-01] | +2.15e-04 | -19.3 |
| shear N=16 omega=1.99 U=0.01 bf16 shift=on sigma int36 rne accum=fp32 | RNE iid | 64 | -1.01e+00 | 4.7e-03 | [-1.02e+00, -1.00e+00] | +9.81e-04 | -216.2 |

## ceiling M (q) RNE rest

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| H=8 omega=1.5 fp32 | RNE iid | 4 | -4.91e-06 | 9.5e-07 | [-7.92e-06, -1.90e-06] | -1.07e-08 | -5.2 |
| H=8 omega=1.5 fp16 | RNE iid | 4 | -7.62e-02 | 2.9e-03 | [-8.54e-02, -6.70e-02] | -7.25e-05 | -26.3 |
| H=8 omega=1.5 bf16 | RNE iid | 4 | -1.11e-01 | 1.0e-01 | [-4.31e-01, +2.09e-01] | +1.36e-03 | -1.1 |
| H=8 omega=1.9 fp32 | RNE iid | 4 | +1.85e-05 | 4.2e-06 | [+5.23e-06, +3.18e-05] | +1.11e-08 | +4.4 |
| H=8 omega=1.9 fp16 | RNE iid | 4 | +1.16e-01 | 4.1e-02 | [-1.41e-02, +2.45e-01] | -6.05e-04 | +2.9 |
| H=8 omega=1.9 bf16 | RNE iid | 4 | -9.30e-01 | 6.9e-02 | [-1.15e+00, -7.12e-01] | -9.30e-04 | -13.5 |
| H=8 omega=1.99 fp32 | RNE iid | 4 | -7.92e-04 | 2.8e-05 | [-8.82e-04, -7.03e-04] | +1.18e-08 | -28.1 |
| H=8 omega=1.99 fp16 | RNE iid | 4 | -6.86e-01 | 2.4e-03 | [-6.93e-01, -6.78e-01] | -5.70e-03 | -285.8 |
| H=8 omega=1.99 bf16 | RNE iid | 4 | -9.55e-01 | 1.5e-03 | [-9.60e-01, -9.50e-01] | -1.44e-03 | -632.0 |
| H=16 omega=1.5 fp32 | RNE iid | 4 | +1.39e-06 | 5.1e-06 | [-1.48e-05, +1.76e-05] | -1.07e-08 | +0.3 |
| H=16 omega=1.5 fp16 | RNE iid | 4 | -1.51e-01 | 4.9e-03 | [-1.66e-01, -1.35e-01] | +7.86e-04 | -31.0 |
| H=16 omega=1.5 bf16 | RNE iid | 4 | -5.60e-01 | 2.3e-03 | [-5.67e-01, -5.52e-01] | +1.36e-03 | -244.7 |
| H=16 omega=1.9 fp32 | RNE iid | 4 | +6.50e-05 | 3.0e-05 | [-3.02e-05, +1.60e-04] | +1.11e-08 | +2.2 |
| H=16 omega=1.9 fp16 | RNE iid | 4 | -5.61e-01 | 1.4e-03 | [-5.66e-01, -5.57e-01] | -6.04e-03 | -403.6 |
| H=16 omega=1.9 bf16 | RNE iid | 4 | -9.32e-01 | 1.5e-03 | [-9.36e-01, -9.27e-01] | -9.30e-04 | -615.7 |
| H=16 omega=1.99 fp32 | RNE iid | 4 | +9.85e-04 | 2.4e-05 | [+9.09e-04, +1.06e-03] | +1.18e-08 | +41.6 |
| H=16 omega=1.99 fp16 | RNE iid | 4 | -9.30e-01 | 1.6e-04 | [-9.30e-01, -9.29e-01] | -5.70e-03 | -5926.3 |
| H=16 omega=1.99 bf16 | RNE iid | 4 | -9.89e-01 | 3.9e-04 | [-9.90e-01, -9.88e-01] | -1.44e-03 | -2556.2 |
| H=32 omega=1.5 fp32 | RNE iid | 4 | -1.86e-04 | 2.1e-05 | [-2.52e-04, -1.19e-04] | -1.07e-08 | -8.8 |
| H=32 omega=1.5 fp16 | RNE iid | 4 | -2.06e-01 | 8.4e-04 | [-2.08e-01, -2.03e-01] | -2.65e-03 | -240.6 |
| H=32 omega=1.5 bf16 | RNE iid | 4 | -8.78e-01 | 1.7e-04 | [-8.79e-01, -8.77e-01] | +1.36e-03 | -5031.5 |
| H=32 omega=1.9 fp32 | RNE iid | 4 | -1.20e-04 | 1.8e-05 | [-1.77e-04, -6.27e-05] | +1.11e-08 | -6.7 |
| H=32 omega=1.9 fp16 | RNE iid | 4 | -8.67e-01 | 1.1e-04 | [-8.67e-01, -8.66e-01] | +3.75e-02 | -8066.3 |
| H=32 omega=1.9 bf16 | RNE iid | 4 | -9.77e-01 | 2.7e-03 | [-9.86e-01, -9.69e-01] | -9.30e-04 | -360.0 |
| H=32 omega=1.99 fp32 | RNE iid | 4 | +4.67e-03 | 3.8e-06 | [+4.66e-03, +4.68e-03] | +1.18e-08 | +1232.1 |
| H=32 omega=1.99 fp16 | RNE iid | 4 | -9.82e-01 | 1.2e-04 | [-9.82e-01, -9.81e-01] | +6.89e-03 | -8151.0 |
| H=32 omega=1.99 bf16 | RNE iid | 4 | -9.97e-01 | 1.3e-05 | [-9.97e-01, -9.97e-01] | -1.44e-03 | -74759.2 |
| H=64 omega=1.5 fp32 | RNE iid | 4 | -9.14e-05 | 9.6e-05 | [-3.95e-04, +2.13e-04] | -1.07e-08 | -1.0 |
| H=64 omega=1.5 fp16 | RNE iid | 4 | -5.94e-01 | 3.4e-04 | [-5.95e-01, -5.93e-01] | -2.95e-02 | -1684.2 |
| H=64 omega=1.5 bf16 | RNE iid | 4 | -9.67e-01 | 1.8e-04 | [-9.68e-01, -9.67e-01] | +1.36e-03 | -5419.7 |
| H=64 omega=1.9 fp32 | RNE iid | 4 | -4.40e-03 | 1.1e-05 | [-4.44e-03, -4.37e-03] | +1.11e-08 | -384.4 |
| H=64 omega=1.9 fp16 | RNE iid | 4 | -9.69e-01 | 1.0e-06 | [-9.69e-01, -9.69e-01] | -4.49e-02 | -898469.8 |
| H=64 omega=1.9 bf16 | RNE iid | 4 | -9.95e-01 | 1.9e-05 | [-9.95e-01, -9.95e-01] | -9.30e-04 | -53519.6 |
| H=64 omega=1.99 fp32 | RNE iid | 4 | -2.96e-02 | 1.6e-05 | [-2.97e-02, -2.96e-02] | +1.18e-08 | -1834.7 |
| H=64 omega=1.99 fp16 | RNE iid | 4 | -9.96e-01 | 2.0e-05 | [-9.96e-01, -9.95e-01] | +6.89e-03 | -49142.4 |
| H=64 omega=1.99 bf16 | RNE iid | 4 | -9.99e-01 | 1.7e-06 | [-9.99e-01, -9.99e-01] | -1.44e-03 | -581501.2 |
| H=128 omega=1.5 fp32 | RNE iid | 4 | +3.90e-04 | 2.2e-05 | [+3.21e-04, +4.59e-04] | -1.07e-08 | +18.0 |
| H=128 omega=1.5 fp16 | RNE iid | 4 | -6.67e-01 | 1.5e-01 | [-1.14e+00, -1.94e-01] | -2.95e-02 | -4.3 |
| H=128 omega=1.5 bf16 | RNE iid | 4 | -9.91e-01 | 2.0e-04 | [-9.92e-01, -9.91e-01] | +1.36e-03 | -5076.3 |
| H=128 omega=1.9 fp32 | RNE iid | 4 | -1.47e-03 | 3.0e-03 | [-1.11e-02, +8.15e-03] | +1.11e-08 | -0.5 |
| H=128 omega=1.9 fp16 | RNE iid | 4 | -9.92e-01 | 1.5e-05 | [-9.92e-01, -9.92e-01] | -4.49e-02 | -62258.9 |
| H=128 omega=1.9 bf16 | RNE iid | 4 | -9.97e-01 | 7.2e-06 | [-9.97e-01, -9.97e-01] | -9.30e-04 | -138130.9 |
| H=128 omega=1.99 fp32 | RNE iid | 4 | -1.11e-01 | 4.7e-03 | [-1.26e-01, -9.64e-02] | +1.18e-08 | -23.6 |
| H=128 omega=1.99 fp16 | RNE iid | 4 | -9.99e-01 | 4.7e-06 | [-9.99e-01, -9.99e-01] | -1.94e-01 | -170265.4 |
| H=128 omega=1.99 bf16 | RNE iid | 4 | -1.00e+00 | 2.2e-07 | [-1.00e+00, -1.00e+00] | -1.44e-03 | -4602127.8 |
| H=256 omega=1.5 fp32 | RNE iid | 4 | -1.12e-03 | 1.5e-03 | [-5.99e-03, +3.75e-03] | -1.07e-08 | -0.7 |
| H=256 omega=1.5 fp16 | RNE iid | 4 | -9.84e-01 | 7.5e-07 | [-9.84e-01, -9.84e-01] | -2.68e-01 | -950484.0 |
| H=256 omega=1.5 bf16 | RNE iid | 4 | nan | nan | - | +1.36e-03 | +nan |
| H=256 omega=1.9 fp32 | RNE iid | 4 | -5.31e-02 | 5.1e-03 | [-6.94e-02, -3.68e-02] | +1.11e-08 | -10.3 |
| H=256 omega=1.9 fp16 | RNE iid | 4 | -9.98e-01 | 1.2e-06 | [-9.98e-01, -9.98e-01] | -1.18e-01 | -745712.4 |
| H=256 omega=1.9 bf16 | RNE iid | 4 | -9.99e-01 | 4.6e-05 | [-9.99e-01, -9.99e-01] | -9.30e-04 | -21631.9 |

## ceiling M (q) RNE exact

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| H=8 omega=1.5 fp32 | RNE iid | 4 | -9.55e-07 | 5.6e-07 | [-2.74e-06, +8.30e-07] | -1.07e-08 | -1.7 |
| H=8 omega=1.5 fp16 | RNE iid | 4 | +6.23e-04 | 1.1e-04 | [+2.79e-04, +9.67e-04] | -7.25e-05 | +6.4 |
| H=8 omega=1.5 bf16 | RNE iid | 4 | +1.60e-01 | 6.3e-02 | [-3.88e-02, +3.59e-01] | +1.36e-03 | +2.5 |
| H=8 omega=1.9 fp32 | RNE iid | 4 | +3.47e-05 | 4.9e-06 | [+1.90e-05, +5.03e-05] | +1.11e-08 | +7.0 |
| H=8 omega=1.9 fp16 | RNE iid | 4 | +1.04e-01 | 3.0e-02 | [+9.50e-03, +1.98e-01] | -6.05e-04 | +3.5 |
| H=8 omega=1.9 bf16 | RNE iid | 4 | -8.05e-01 | 7.7e-02 | [-1.05e+00, -5.60e-01] | -9.30e-04 | -10.4 |
| H=8 omega=1.99 fp32 | RNE iid | 4 | -6.95e-04 | 9.3e-05 | [-9.89e-04, -4.00e-04] | +1.18e-08 | -7.5 |
| H=8 omega=1.99 fp16 | RNE iid | 4 | -5.88e-01 | 1.8e-02 | [-6.44e-01, -5.32e-01] | -5.70e-03 | -33.2 |
| H=8 omega=1.99 bf16 | RNE iid | 4 | -4.66e-01 | 1.6e-02 | [-5.17e-01, -4.15e-01] | -1.44e-03 | -28.9 |
| H=16 omega=1.5 fp32 | RNE iid | 4 | +3.77e-06 | 2.0e-06 | [-2.70e-06, +1.02e-05] | -1.07e-08 | +1.9 |
| H=16 omega=1.5 fp16 | RNE iid | 4 | -4.65e-03 | 1.0e-03 | [-7.95e-03, -1.35e-03] | +7.86e-04 | -5.2 |
| H=16 omega=1.5 bf16 | RNE iid | 4 | -1.61e-01 | 7.3e-02 | [-3.92e-01, +7.08e-02] | +1.36e-03 | -2.2 |
| H=16 omega=1.9 fp32 | RNE iid | 4 | +4.93e-05 | 3.3e-05 | [-5.48e-05, +1.53e-04] | +1.11e-08 | +1.5 |
| H=16 omega=1.9 fp16 | RNE iid | 4 | -4.50e-01 | 3.7e-04 | [-4.51e-01, -4.49e-01] | -6.04e-03 | -1196.7 |
| H=16 omega=1.9 bf16 | RNE iid | 4 | +1.38e+00 | 1.2e+00 | [-2.28e+00, +5.04e+00] | -9.30e-04 | +1.2 |
| H=16 omega=1.99 fp32 | RNE iid | 4 | -1.14e-03 | 2.9e-05 | [-1.24e-03, -1.05e-03] | +1.18e-08 | -38.8 |
| H=16 omega=1.99 fp16 | RNE iid | 4 | -7.56e-01 | 6.1e-02 | [-9.49e-01, -5.64e-01] | -5.70e-03 | -12.4 |
| H=16 omega=1.99 bf16 | RNE iid | 4 | +4.54e+00 | 4.6e+00 | [-9.99e+00, +1.91e+01] | -1.44e-03 | +1.0 |
| H=32 omega=1.5 fp32 | RNE iid | 4 | -1.32e-04 | 6.4e-06 | [-1.52e-04, -1.11e-04] | -1.07e-08 | -20.5 |
| H=32 omega=1.5 fp16 | RNE iid | 4 | -1.23e-01 | 3.3e-02 | [-2.27e-01, -1.92e-02] | -2.65e-03 | -3.7 |
| H=32 omega=1.5 bf16 | RNE iid | 4 | +1.44e-01 | 6.2e-04 | [+1.42e-01, +1.46e-01] | +1.36e-03 | +231.8 |
| H=32 omega=1.9 fp32 | RNE iid | 4 | -1.30e-04 | 1.8e-05 | [-1.88e-04, -7.19e-05] | +1.11e-08 | -7.1 |
| H=32 omega=1.9 fp16 | RNE iid | 4 | -7.32e-01 | 5.1e-02 | [-8.94e-01, -5.70e-01] | +3.75e-02 | -15.1 |
| H=32 omega=1.9 bf16 | RNE iid | 4 | -2.79e-01 | 4.0e-01 | [-1.56e+00, +1.00e+00] | -9.30e-04 | -0.7 |
| H=32 omega=1.99 fp32 | RNE iid | 4 | +4.67e-03 | 4.9e-06 | [+4.65e-03, +4.68e-03] | +1.18e-08 | +953.8 |
| H=32 omega=1.99 fp16 | RNE iid | 4 | -8.21e-01 | 4.0e-02 | [-9.50e-01, -6.93e-01] | +6.89e-03 | -20.5 |
| H=32 omega=1.99 bf16 | RNE iid | 4 | +4.74e+00 | 5.1e+00 | [-1.16e+01, +2.10e+01] | -1.44e-03 | +0.9 |
| H=64 omega=1.5 fp32 | RNE iid | 4 | -4.35e-05 | 4.0e-05 | [-1.69e-04, +8.25e-05] | -1.07e-08 | -1.1 |
| H=64 omega=1.5 fp16 | RNE iid | 4 | -1.94e-01 | 1.3e-01 | [-6.11e-01, +2.22e-01] | -2.95e-02 | -1.3 |
| H=64 omega=1.5 bf16 | RNE iid | 4 | +4.43e-01 | 1.2e-01 | [+7.51e-02, +8.11e-01] | +1.36e-03 | +3.8 |
| H=64 omega=1.9 fp32 | RNE iid | 4 | -3.29e-03 | 6.3e-04 | [-5.31e-03, -1.28e-03] | +1.11e-08 | -5.2 |
| H=64 omega=1.9 fp16 | RNE iid | 4 | -8.76e-01 | 6.1e-02 | [-1.07e+00, -6.82e-01] | -4.49e-02 | -13.6 |
| H=64 omega=1.9 bf16 | RNE iid | 4 | +4.78e-01 | 2.3e-04 | [+4.77e-01, +4.79e-01] | -9.30e-04 | +2066.1 |
| H=64 omega=1.99 fp32 | RNE iid | 4 | +9.87e-03 | 6.2e-04 | [+7.90e-03, +1.19e-02] | +1.18e-08 | +15.9 |
| H=64 omega=1.99 fp16 | RNE iid | 4 | -9.96e-01 | 9.8e-05 | [-9.96e-01, -9.95e-01] | +6.89e-03 | -10254.0 |
| H=64 omega=1.99 bf16 | RNE iid | 4 | nan | nan | - | -1.44e-03 | +nan |
| H=128 omega=1.5 fp32 | RNE iid | 4 | +4.95e-04 | 3.4e-05 | [+3.88e-04, +6.03e-04] | -1.07e-08 | +14.7 |
| H=128 omega=1.5 fp16 | RNE iid | 4 | +9.73e+00 | 5.8e+00 | [-8.77e+00, +2.82e+01] | -2.95e-02 | +1.7 |
| H=128 omega=1.5 bf16 | RNE iid | 4 | +4.44e-01 | 1.0e-02 | [+4.11e-01, +4.78e-01] | +1.36e-03 | +42.3 |
| H=128 omega=1.9 fp32 | RNE iid | 4 | +6.34e-03 | 8.8e-07 | [+6.34e-03, +6.34e-03] | +1.11e-08 | +7190.2 |
| H=128 omega=1.9 fp16 | RNE iid | 4 | -9.60e-01 | 1.0e-02 | [-9.93e-01, -9.27e-01] | -4.49e-02 | -88.3 |
| H=128 omega=1.9 bf16 | RNE iid | 4 | +5.08e-01 | 1.9e-04 | [+5.08e-01, +5.09e-01] | -9.30e-04 | +2654.5 |
| H=128 omega=1.99 fp32 | RNE iid | 4 | -8.69e-02 | 2.2e-02 | [-1.58e-01, -1.54e-02] | +1.18e-08 | -3.9 |
| H=128 omega=1.99 fp16 | RNE iid | 4 | -9.89e-01 | 4.9e-03 | [-1.00e+00, -9.74e-01] | -1.94e-01 | -163.7 |
| H=128 omega=1.99 bf16 | RNE iid | 4 | -5.63e-01 | 3.6e-01 | [-1.72e+00, +5.97e-01] | -1.44e-03 | -1.5 |
| H=256 omega=1.5 fp32 | RNE iid | 4 | +1.83e-04 | 5.0e-05 | [+2.51e-05, +3.42e-04] | -1.07e-08 | +3.7 |
| H=256 omega=1.5 fp16 | RNE iid | 4 | -9.50e-01 | 3.5e-04 | [-9.51e-01, -9.49e-01] | -2.68e-01 | -1942.7 |
| H=256 omega=1.5 bf16 | RNE iid | 4 | +5.05e-01 | 1.2e-03 | [+5.01e-01, +5.09e-01] | +1.36e-03 | +407.4 |
| H=256 omega=1.9 fp32 | RNE iid | 4 | -4.87e-02 | 1.7e-03 | [-5.42e-02, -4.32e-02] | +1.11e-08 | -28.3 |
| H=256 omega=1.9 fp16 | RNE iid | 4 | -9.85e-01 | 1.3e-02 | [-1.03e+00, -9.45e-01] | -1.18e-01 | -68.3 |
| H=256 omega=1.9 bf16 | RNE iid | 4 | +1.06e+01 | 5.8e+00 | [-7.94e+00, +2.92e+01] | -9.30e-04 | +1.8 |
| H=256 omega=1.99 fp32 | RNE iid | 2 | +4.07e-01 | 1.3e-02 | [+2.40e-01, +5.75e-01] | +1.18e-08 | +31.0 |
| H=256 omega=1.99 fp16 | RNE iid | 2 | nan | nan | - | -1.00e+00 | +nan |
| H=256 omega=1.99 bf16 | RNE iid | 2 | nan | nan | - | -1.44e-03 | +nan |

## ceiling M (q) SR exact

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| H=8 omega=1.5 fp16 | SR | 8 | -5.80e-04 | 7.1e-04 | [-2.25e-03, +1.09e-03] | -7.25e-05 | -0.7 |
| H=8 omega=1.5 bf16 | SR | 8 | +3.32e-03 | 7.7e-03 | [-1.48e-02, +2.14e-02] | +1.36e-03 | +0.3 |
| H=8 omega=1.9 fp16 | SR | 8 | -3.63e-03 | 1.7e-03 | [-7.71e-03, +4.53e-04] | -6.05e-04 | -1.8 |
| H=8 omega=1.9 bf16 | SR | 8 | -2.30e-02 | 1.4e-02 | [-5.56e-02, +9.56e-03] | -9.30e-04 | -1.6 |
| H=8 omega=1.99 fp16 | SR | 8 | +3.53e-03 | 6.7e-03 | [-1.22e-02, +1.93e-02] | -5.70e-03 | +1.4 |
| H=8 omega=1.99 bf16 | SR | 8 | +1.22e-02 | 5.5e-02 | [-1.18e-01, +1.43e-01] | -1.44e-03 | +0.2 |
| H=16 omega=1.5 fp16 | SR | 8 | -3.24e-04 | 1.7e-03 | [-4.35e-03, +3.70e-03] | +7.86e-04 | -0.7 |
| H=16 omega=1.5 bf16 | SR | 8 | +3.83e-03 | 1.2e-02 | [-2.41e-02, +3.18e-02] | +1.36e-03 | +0.2 |
| H=16 omega=1.9 fp16 | SR | 8 | +4.10e-04 | 4.4e-03 | [-1.01e-02, +1.09e-02] | -6.04e-03 | +1.5 |
| H=16 omega=1.9 bf16 | SR | 8 | -3.75e-02 | 2.3e-02 | [-9.11e-02, +1.62e-02] | -9.30e-04 | -1.6 |
| H=16 omega=1.99 fp16 | SR | 8 | -2.83e-02 | 9.4e-03 | [-5.06e-02, -5.94e-03] | -5.70e-03 | -2.4 |
| H=16 omega=1.99 bf16 | SR | 8 | -5.32e-03 | 9.7e-02 | [-2.34e-01, +2.24e-01] | -1.44e-03 | -0.0 |
| H=32 omega=1.5 fp16 | SR | 8 | -1.08e-03 | 2.5e-03 | [-7.10e-03, +4.94e-03] | -2.65e-03 | +0.6 |
| H=32 omega=1.5 bf16 | SR | 8 | +3.34e-03 | 1.4e-02 | [-2.86e-02, +3.53e-02] | +1.36e-03 | +0.1 |
| H=32 omega=1.9 fp16 | SR | 8 | +3.54e-02 | 4.1e-03 | [+2.57e-02, +4.51e-02] | +3.75e-02 | -0.5 |
| H=32 omega=1.9 bf16 | SR | 8 | -1.29e-03 | 3.4e-02 | [-8.14e-02, +7.89e-02] | -9.30e-04 | -0.0 |
| H=32 omega=1.99 fp16 | SR | 8 | -4.13e-03 | 1.6e-02 | [-4.15e-02, +3.32e-02] | +6.89e-03 | -0.7 |
| H=32 omega=1.99 bf16 | SR | 8 | +4.29e-01 | 2.8e-01 | [-2.33e-01, +1.09e+00] | -1.44e-03 | +1.5 |
| H=64 omega=1.5 fp16 | SR | 8 | -3.12e-02 | 2.2e-03 | [-3.63e-02, -2.61e-02] | -2.95e-02 | -0.8 |
| H=64 omega=1.5 bf16 | SR | 8 | -3.31e-02 | 1.8e-02 | [-7.66e-02, +1.04e-02] | +1.36e-03 | -1.9 |
| H=64 omega=1.9 fp16 | SR | 8 | -3.18e-02 | 5.0e-03 | [-4.37e-02, -1.99e-02] | -4.49e-02 | +2.6 |
| H=64 omega=1.9 bf16 | SR | 8 | +4.73e-02 | 7.9e-02 | [-1.39e-01, +2.34e-01] | -9.30e-04 | +0.6 |
| H=64 omega=1.99 fp16 | SR | 8 | -1.63e-02 | 1.5e-02 | [-5.29e-02, +2.02e-02] | +6.89e-03 | -1.5 |
| H=64 omega=1.99 bf16 | SR | 8 | nan | nan | - | -1.44e-03 | +nan |
| H=128 omega=1.5 fp16 | SR | 8 | -2.31e-02 | 2.1e-03 | [-2.80e-02, -1.82e-02] | -2.95e-02 | +3.1 |
| H=128 omega=1.5 bf16 | SR | 8 | +2.68e-03 | 1.7e-02 | [-3.78e-02, +4.31e-02] | +1.36e-03 | +0.1 |
| H=128 omega=1.9 fp16 | SR | 8 | -3.72e-02 | 5.3e-03 | [-4.97e-02, -2.48e-02] | -4.49e-02 | +1.5 |
| H=128 omega=1.9 bf16 | SR | 8 | -4.18e-03 | 6.0e-02 | [-1.46e-01, +1.38e-01] | -9.30e-04 | -0.1 |
| H=128 omega=1.99 fp16 | SR | 8 | -1.25e-01 | 3.3e-02 | [-2.04e-01, -4.72e-02] | -1.94e-01 | +2.1 |
| H=128 omega=1.99 bf16 | SR | 8 | nan | nan | - | -1.44e-03 | +nan |
| H=256 omega=1.5 fp16 | SR | 4 | -2.35e-01 | 2.7e-03 | [-2.44e-01, -2.27e-01] | -2.68e-01 | +11.8 |
| H=256 omega=1.5 bf16 | SR | 4 | +2.53e-02 | 2.5e-02 | [-5.30e-02, +1.04e-01] | +1.36e-03 | +1.0 |
| H=256 omega=1.9 fp16 | SR | 4 | -8.81e-02 | 6.0e-03 | [-1.07e-01, -6.89e-02] | -1.18e-01 | +5.0 |
| H=256 omega=1.9 bf16 | SR | 4 | -1.77e-02 | 8.4e-02 | [-2.85e-01, +2.50e-01] | -9.30e-04 | -0.2 |
| H=256 omega=1.99 fp16 | SR | 4 | -8.33e-01 | 3.0e-02 | [-9.28e-01, -7.38e-01] | -1.00e+00 | +5.6 |

## ceiling M (q) SR rest

| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |
|---|---|---|---|---|---|---|---|
| H=8 omega=1.5 fp16 | SR | 8 | -1.77e-03 | 5.5e-04 | [-3.06e-03, -4.77e-04] | -7.25e-05 | -3.1 |
| H=8 omega=1.5 bf16 | SR | 8 | -1.49e-02 | 6.9e-03 | [-3.12e-02, +1.46e-03] | +1.36e-03 | -2.4 |
| H=8 omega=1.9 fp16 | SR | 8 | -3.41e-03 | 2.7e-03 | [-9.83e-03, +3.00e-03] | -6.05e-04 | -1.0 |
| H=8 omega=1.9 bf16 | SR | 8 | -7.71e-03 | 1.9e-02 | [-5.16e-02, +3.62e-02] | -9.30e-04 | -0.4 |
| H=8 omega=1.99 fp16 | SR | 8 | -7.58e-03 | 1.0e-02 | [-3.22e-02, +1.70e-02] | -5.70e-03 | -0.2 |
| H=8 omega=1.99 bf16 | SR | 8 | +4.02e-02 | 7.9e-02 | [-1.47e-01, +2.27e-01] | -1.44e-03 | +0.5 |
| H=16 omega=1.5 fp16 | SR | 8 | +2.09e-03 | 9.5e-04 | [-1.72e-04, +4.34e-03] | +7.86e-04 | +1.4 |
| H=16 omega=1.5 bf16 | SR | 8 | -5.89e-04 | 4.0e-03 | [-1.00e-02, +8.82e-03] | +1.36e-03 | -0.5 |
| H=16 omega=1.9 fp16 | SR | 8 | -5.26e-03 | 2.5e-03 | [-1.11e-02, +5.97e-04] | -6.04e-03 | +0.3 |
| H=16 omega=1.9 bf16 | SR | 8 | +3.43e-02 | 1.5e-02 | [-9.16e-04, +6.95e-02] | -9.30e-04 | +2.4 |
| H=16 omega=1.99 fp16 | SR | 8 | -1.36e-02 | 1.3e-02 | [-4.41e-02, +1.68e-02] | -5.70e-03 | -0.6 |
| H=16 omega=1.99 bf16 | SR | 8 | +1.81e-02 | 1.1e-01 | [-2.39e-01, +2.75e-01] | -1.44e-03 | +0.2 |
| H=32 omega=1.5 fp16 | SR | 8 | -2.84e-03 | 1.0e-03 | [-5.23e-03, -4.55e-04] | -2.65e-03 | -0.2 |
| H=32 omega=1.5 bf16 | SR | 8 | -5.75e-03 | 1.0e-02 | [-2.98e-02, +1.83e-02] | +1.36e-03 | -0.7 |
| H=32 omega=1.9 fp16 | SR | 8 | +3.93e-02 | 3.2e-03 | [+3.18e-02, +4.69e-02] | +3.75e-02 | +0.6 |
| H=32 omega=1.9 bf16 | SR | 8 | +3.71e-02 | 4.7e-02 | [-7.50e-02, +1.49e-01] | -9.30e-04 | +0.8 |
| H=32 omega=1.99 fp16 | SR | 8 | +4.76e-03 | 1.2e-02 | [-2.26e-02, +3.21e-02] | +6.89e-03 | -0.2 |
| H=32 omega=1.99 bf16 | SR | 8 | +3.88e-02 | 2.1e-01 | [-4.62e-01, +5.40e-01] | -1.44e-03 | +0.2 |
| H=64 omega=1.5 fp16 | SR | 8 | -2.83e-02 | 2.9e-03 | [-3.52e-02, -2.15e-02] | -2.95e-02 | +0.4 |
| H=64 omega=1.5 bf16 | SR | 8 | +2.10e-02 | 1.6e-02 | [-1.58e-02, +5.77e-02] | +1.36e-03 | +1.3 |
| H=64 omega=1.9 fp16 | SR | 8 | -4.05e-02 | 7.4e-03 | [-5.80e-02, -2.30e-02] | -4.49e-02 | +0.6 |
| H=64 omega=1.9 bf16 | SR | 8 | -4.93e-02 | 3.3e-02 | [-1.26e-01, +2.77e-02] | -9.30e-04 | -1.5 |
| H=64 omega=1.99 fp16 | SR | 8 | +2.22e-02 | 2.0e-02 | [-2.58e-02, +7.01e-02] | +6.89e-03 | +0.8 |
| H=64 omega=1.99 bf16 | SR | 8 | nan | nan | - | -1.44e-03 | +nan |
