### shear N=32 omega=1.9 (3000 steps, U=0.01): fp32 arithmetic, 16-bit storage

| storage | store rounding | shift | relax | weights | replicas | measured | +- (1 s.e.) | predicted | fully 16-bit (sweep.md) | +- |
|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | rne | on | omega | rounded | 4 | +6.71e-04 | 2.4e-03 | -4.13e-05 | +1.36e+00 | 5.1e-03 |
| fp16 | rne | off | omega | rounded | 4 | -3.95e-01 | 3.5e-01 | +3.85e-07 | - | - |
| fp16 | rne | on | sigma | int36 | 4 | +7.54e-04 | 7.6e-04 | +1.57e-08 | -1.66e-01 | 6.8e-03 |
| fp16 | sr | on | omega | rounded | 16 | +5.29e-05 | 7.8e-05 | -4.13e-05 | +1.36e+00 | 8.8e-04 |
| fp16 | sr | off | omega | rounded | 16 | +8.77e-04 | 5.3e-03 | +3.85e-07 | - | - |
| fp16 | sr | on | sigma | int36 | 16 | -3.74e-05 | 9.6e-05 | +1.57e-08 | +5.65e-04 | 8.2e-04 |
| bf16 | rne | on | omega | rounded | 4 | -1.99e-02 | 1.6e-02 | -4.13e-05 | nan | nan |
| bf16 | rne | off | omega | rounded | 4 | -1.00e+00 | 4.6e-16 | +3.85e-07 | - | - |
| bf16 | rne | on | sigma | int36 | 4 | -2.53e-02 | 2.2e-02 | +1.57e-08 | -9.36e-01 | 1.4e-01 |
| bf16 | sr | on | omega | rounded | 16 | +1.06e-05 | 7.2e-04 | -4.13e-05 | nan | nan |
| bf16 | sr | off | omega | rounded | 16 | +1.04e-01 | 5.2e-02 | +3.85e-07 | - | - |
| bf16 | sr | on | sigma | int36 | 16 | -3.48e-04 | 9.5e-04 | +1.57e-08 | +7.42e-04 | 4.9e-03 |

### tgv N=32 omega=1.9 (1500 steps, U=0.01): fp32 arithmetic, 16-bit storage

| storage | store rounding | shift | relax | weights | replicas | measured | +- (1 s.e.) | predicted | fully 16-bit (sweep.md) | +- |
|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | rne | on | omega | rounded | 4 | +5.65e-05 | 1.3e-04 | -2.05e-05 | +6.74e-01 | 4.9e-04 |
| fp16 | rne | off | omega | rounded | 4 | -4.00e-02 | 1.7e-02 | +3.85e-07 | - | - |
| fp16 | rne | on | sigma | int36 | 4 | -5.16e-04 | 3.3e-04 | +1.57e-08 | -7.20e-03 | 1.6e-03 |
| fp16 | sr | on | omega | rounded | 16 | -4.68e-05 | 6.6e-05 | -2.05e-05 | +6.79e-01 | 4.3e-04 |
| fp16 | sr | off | omega | rounded | 16 | -2.77e-04 | 3.9e-03 | +3.85e-07 | - | - |
| fp16 | sr | on | sigma | int36 | 16 | -6.20e-05 | 5.3e-05 | +1.57e-08 | +1.89e-04 | 4.2e-04 |
| bf16 | rne | on | omega | rounded | 4 | +7.94e-04 | 2.0e-03 | -2.05e-05 | nan | nan |
| bf16 | rne | off | omega | rounded | 4 | +4.64e-01 | 1.7e-01 | +3.85e-07 | - | - |
| bf16 | rne | on | sigma | int36 | 4 | +1.55e-03 | 2.3e-03 | +1.57e-08 | -2.23e-01 | 1.2e-02 |
| bf16 | sr | on | omega | rounded | 16 | +2.11e-04 | 4.2e-04 | -2.05e-05 | nan | nan |
| bf16 | sr | off | omega | rounded | 16 | +2.93e-02 | 3.0e-02 | +3.85e-07 | - | - |
| bf16 | sr | on | sigma | int36 | 16 | +3.90e-04 | 2.9e-04 | +1.57e-08 | +3.38e-03 | 4.2e-03 |

### shear N=16 omega=1.99 (8000 steps, U=0.01): fp32 arithmetic, 16-bit storage

| storage | store rounding | shift | relax | weights | replicas | measured | +- (1 s.e.) | predicted | fully 16-bit (sweep.md) | +- |
|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | rne | on | omega | rounded | 64 | +2.17e-05 | 5.0e-04 | -1.13e-04 | - | - |
| fp16 | rne | off | omega | rounded | 64 | nan | nan | +5.17e-07 | - | - |
| fp16 | rne | on | sigma | int36 | 64 | -1.01e-03 | 5.1e-04 | -2.24e-08 | -1.62e-02 | 4.7e-02 |
| fp16 | sr | on | omega | rounded | 128 | -1.38e-04 | 9.2e-05 | -1.13e-04 | - | - |
| fp16 | sr | off | omega | rounded | 128 | +9.64e-02 | 1.2e-02 | +5.17e-07 | - | - |
| fp16 | sr | on | sigma | int36 | 128 | -5.04e-05 | 1.1e-04 | -2.24e-08 | +1.62e-03 | 9.2e-04 |
| bf16 | rne | on | omega | rounded | 64 | +2.10e-02 | 5.2e-03 | -1.13e-04 | - | - |
| bf16 | rne | off | omega | rounded | 64 | nan | nan | +5.17e-07 | - | - |
| bf16 | rne | on | sigma | int36 | 64 | +2.22e-02 | 4.1e-03 | -2.24e-08 | -8.89e-01 | 3.4e-02 |
| bf16 | sr | on | omega | rounded | 128 | -4.59e-04 | 8.8e-04 | -1.13e-04 | - | - |
| bf16 | sr | off | omega | rounded | 128 | nan | nan | +5.17e-07 | - | - |
| bf16 | sr | on | sigma | int36 | 128 | -2.70e-04 | 8.1e-04 | -2.24e-08 | +4.54e-02 | 8.2e-03 |
