# v14 preliminary probes (before the registration of the main design)

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


## Smoke: N = 16 squares, U = 0.08, 20 flow-through times, salt hw14smoke (2 - omega series of the first brief: 2e-2, 2e-3, 2e-4, 2e-5, 1e-6)

| format | rounding | collision | 2 - omega | first non-finite (T_a) | replicas non-finite | Eoth_b / Esig at end | s per node-step-replica (us) |
|---|---|---|---|---|---|---|---|
| bf16 | rne | irb/bgk | 2e-02 | - | 0/4 | 1.1e-07 | 2.26 |
| bf16 | rne | irb/bgk | 2e-03 | 2.35 | 4/4 | 0.94 | 2.96 |
| bf16 | rne | irb/bgk | 2e-04 | 2.35 | 2/4 | 0.12 | 3.68 |
| bf16 | rne | irb/bgk | 2e-05 | 2.35 | 3/4 | 2.4e+02 | 2.81 |
| bf16 | rne | irb/bgk | 1e-06 | 2.35 | 2/4 | 2 | 3.10 |
| bf16 | rne | proj/bgk | 2e-02 | - | 0/4 | 1.1e-07 | 4.33 |
| bf16 | rne | proj/bgk | 2e-03 | 2.85 | 4/4 | 0.94 | 3.95 |
| bf16 | rne | proj/bgk | 2e-04 | 2.35 | 3/4 | 1.8e+02 | 3.42 |
| bf16 | rne | proj/bgk | 2e-05 | 2.35 | 4/4 | 9.3e+02 | 3.56 |
| bf16 | rne | proj/bgk | 1e-06 | 2.35 | 4/4 | 2 | 3.95 |
| bf16 | rne | std/bgk | 2e-02 | - | 0/4 | 1.1e-07 | 2.30 |
| bf16 | rne | std/bgk | 2e-03 | 2.35 | 4/4 | 0.94 | 2.26 |
| bf16 | rne | std/bgk | 2e-04 | 2.35 | 4/4 | 1.8e+02 | 2.89 |
| bf16 | rne | std/bgk | 2e-05 | 2.35 | 4/4 | 0.18 | 2.39 |
| bf16 | rne | std/bgk | 1e-06 | 2.85 | 4/4 | 2 | 2.20 |
| bf16 | rne | std/l4 | 2e-02 | - | 0/4 | 0.0017 | 3.34 |
| bf16 | rne | std/l4 | 2e-03 | 2.85 | 4/4 | 9.1e-06 | 3.93 |
| bf16 | rne | std/l4 | 2e-04 | 2.85 | 4/4 | 2.4e-05 | 3.37 |
| bf16 | rne | std/l4 | 2e-05 | 2.85 | 4/4 | 1.9e-05 | 3.94 |
| bf16 | rne | std/l4 | 1e-06 | 2.35 | 4/4 | 2.3e-05 | 5.27 |
| bf16 | sr | irb/bgk | 2e-02 | - | 0/8 | 1.9e-07 | 2.66 |
| bf16 | sr | irb/bgk | 2e-03 | 2.35 | 7/8 | 0.67 | 4.28 |
| bf16 | sr | irb/bgk | 2e-04 | 2.35 | 8/8 | 1.8e+03 | 2.43 |
| bf16 | sr | irb/bgk | 2e-05 | 2.35 | 8/8 | 2.1e+02 | 3.09 |
| bf16 | sr | irb/bgk | 1e-06 | 2.35 | 7/8 | 2.9e+02 | 2.43 |
| bf16 | sr | proj/bgk | 2e-02 | - | 0/8 | 1.9e-07 | 3.49 |
| bf16 | sr | proj/bgk | 2e-03 | 2.35 | 8/8 | 0.67 | 3.13 |
| bf16 | sr | proj/bgk | 2e-04 | 2.35 | 8/8 | 1.1e+03 | 4.02 |
| bf16 | sr | proj/bgk | 2e-05 | 2.35 | 8/8 | 1.5e+02 | 4.64 |
| bf16 | sr | proj/bgk | 1e-06 | 2.35 | 7/8 | 2.7e+02 | 3.16 |
| bf16 | sr | std/bgk | 2e-02 | - | 0/8 | 1.9e-07 | 2.12 |
| bf16 | sr | std/bgk | 2e-03 | 2.35 | 8/8 | 0.67 | 1.98 |
| bf16 | sr | std/bgk | 2e-04 | 2.35 | 7/8 | 0.06 | 2.38 |
| bf16 | sr | std/bgk | 2e-05 | 2.35 | 8/8 | 0.11 | 2.22 |
| bf16 | sr | std/bgk | 1e-06 | 2.35 | 8/8 | 3.1e+02 | 2.26 |
| bf16 | sr | std/l4 | 2e-02 | - | 0/8 | 0.0032 | 3.58 |
| bf16 | sr | std/l4 | 2e-03 | 2.35 | 8/8 | 1.8e-05 | 3.17 |
| bf16 | sr | std/l4 | 2e-04 | 2.35 | 4/8 | 1.4e-05 | 3.38 |
| bf16 | sr | std/l4 | 2e-05 | 2.35 | 3/8 | 9.1e-06 | 3.70 |
| bf16 | sr | std/l4 | 1e-06 | 2.35 | 2/8 | 1.4e-05 | 3.41 |
| fp16 | rne | irb/bgk | 2e-02 | - | 0/4 | 2e-09 | 2.19 |
| fp16 | rne | irb/bgk | 2e-03 | 3.46 | 4/4 | 1.6 | 2.43 |
| fp16 | rne | irb/bgk | 2e-04 | 2.85 | 4/4 | 1.1e+03 | 2.26 |
| fp16 | rne | irb/bgk | 2e-05 | 2.85 | 4/4 | 0.08 | 2.56 |
| fp16 | rne | irb/bgk | 1e-06 | 3.46 | 4/4 | 2.3e+02 | 2.20 |
| fp16 | rne | proj/bgk | 2e-02 | - | 0/4 | 2e-09 | 3.00 |
| fp16 | rne | proj/bgk | 2e-03 | 3.46 | 4/4 | 1.6 | 3.28 |
| fp16 | rne | proj/bgk | 2e-04 | 2.85 | 4/4 | 3.2e+02 | 2.97 |
| fp16 | rne | proj/bgk | 2e-05 | 2.85 | 4/4 | 0.08 | 2.99 |
| fp16 | rne | proj/bgk | 1e-06 | 2.85 | 4/4 | 3.2e+02 | 3.38 |
| fp16 | rne | std/bgk | 2e-02 | - | 0/4 | 2e-09 | 2.14 |
| fp16 | rne | std/bgk | 2e-03 | 2.85 | 4/4 | 1.6 | 2.34 |
| fp16 | rne | std/bgk | 2e-04 | 2.85 | 3/4 | 0.071 | 2.53 |
| fp16 | rne | std/bgk | 2e-05 | 2.85 | 4/4 | 0.08 | 2.36 |
| fp16 | rne | std/bgk | 1e-06 | 2.85 | 4/4 | 2.2e+02 | 2.53 |
| fp16 | rne | std/l4 | 2e-02 | - | 0/4 | 0.00011 | 3.37 |
| fp16 | rne | std/l4 | 2e-03 | 5.11 | 4/4 | 0.0014 | 4.38 |
| fp16 | rne | std/l4 | 2e-04 | 5.11 | 4/4 | 0.00017 | 3.49 |
| fp16 | rne | std/l4 | 2e-05 | 5.11 | 4/4 | 0.0002 | 3.42 |
| fp16 | rne | std/l4 | 1e-06 | 5.11 | 4/4 | 0.00016 | 3.23 |
| fp16 | sr | irb/bgk | 2e-02 | - | 0/8 | 1.9e-09 | 2.42 |
| fp16 | sr | irb/bgk | 2e-03 | 3.46 | 8/8 | 3 | 2.46 |
| fp16 | sr | irb/bgk | 2e-04 | 2.85 | 8/8 | 2.5e+02 | 2.63 |
| fp16 | sr | irb/bgk | 2e-05 | 2.85 | 8/8 | 1.5e+02 | 2.53 |
| fp16 | sr | irb/bgk | 1e-06 | 2.85 | 8/8 | 3.1e+02 | 2.13 |
| fp16 | sr | proj/bgk | 2e-02 | - | 0/8 | 1.9e-09 | 3.65 |
| fp16 | sr | proj/bgk | 2e-03 | 2.85 | 8/8 | 3 | 3.02 |
| fp16 | sr | proj/bgk | 2e-04 | 2.85 | 8/8 | 2.1e+02 | 3.63 |
| fp16 | sr | proj/bgk | 2e-05 | 2.85 | 6/8 | 0.14 | 3.25 |
| fp16 | sr | proj/bgk | 1e-06 | 2.85 | 8/8 | 0.2 | 3.50 |
| fp16 | sr | std/bgk | 2e-02 | - | 0/8 | 1.9e-09 | 2.20 |
| fp16 | sr | std/bgk | 2e-03 | 2.85 | 8/8 | 3 | 2.30 |
| fp16 | sr | std/bgk | 2e-04 | 2.85 | 8/8 | 0.16 | 2.38 |
| fp16 | sr | std/bgk | 2e-05 | 2.85 | 8/8 | 0.14 | 2.33 |
| fp16 | sr | std/bgk | 1e-06 | 2.85 | 8/8 | 0.2 | 2.32 |
| fp16 | sr | std/l4 | 2e-02 | - | 0/8 | 9.8e-05 | 3.32 |
| fp16 | sr | std/l4 | 2e-03 | 5.11 | 8/8 | 0.0011 | 3.27 |
| fp16 | sr | std/l4 | 2e-04 | 4.21 | 8/8 | 0.00035 | 3.18 |
| fp16 | sr | std/l4 | 2e-05 | 4.21 | 8/8 | 0.00021 | 3.51 |
| fp16 | sr | std/l4 | 1e-06 | 4.21 | 8/8 | 0.0001 | 3.29 |

## fp64 alone on N x N squares (seed: the dither of the format, or the exact x-invariant state)

Onset: first snapshot with Eoth (energy outside the wave mode and the mean flow, over U^2/2) above 10 times its initial value; blow-up: Eoth > 200 or non-finite; growth: e-folds of Eoth per flow-through time from the onset to the last snapshot.

| collision | seed | 2 - omega | U | N | Eoth(0) | onset (T_a) | blow-up (T_a) | growth per T_a | A_end |
|---|---|---|---|---|---|---|---|---|---|
| std/bgk | dither bf16 | 2e-02 | 0.08 | 16 | 1e-06 | - | - | - | 0.0051 |
| std/bgk | dither bf16 | 2e-02 | 0.08 | 24 | 1e-06 | - | - | - | 0.0305 |
| std/bgk | dither bf16 | 2e-02 | 0.08 | 48 | 1e-06 | - | - | - | 0.176 |
| std/bgk | dither bf16 | 2e-02 | 0.04 | 16 | 1e-06 | - | - | - | 2.64e-05 |
| std/bgk | dither bf16 | 2e-02 | 0.04 | 24 | 1e-06 | - | - | - | 0.000935 |
| std/bgk | dither bf16 | 2e-02 | 0.04 | 48 | 1e-06 | - | - | - | 0.0311 |
| std/bgk | dither bf16 | 2e-02 | 0.02 | 16 | 1e-06 | - | - | - | 0.00178 |
| std/bgk | dither bf16 | 2e-02 | 0.02 | 24 | 1e-06 | - | - | - | 0.0152 |
| std/bgk | dither bf16 | 2e-02 | 0.02 | 48 | 1e-06 | - | - | - | 0.125 |
| std/bgk | dither bf16 | 2e-02 | 0.01 | 16 | 8e-07 | - | - | - | 3.21e-06 |
| std/bgk | dither bf16 | 2e-02 | 0.01 | 24 | 8e-07 | - | - | - | 0.000232 |
| std/bgk | dither bf16 | 2e-02 | 0.01 | 48 | 1e-06 | - | - | - | 0.0155 |
| std/bgk | dither bf16 | 2e-03 | 0.08 | 16 | 1e-06 | 1.80 | 3.67 | 10.7 | 15.6 |
| std/bgk | dither bf16 | 2e-03 | 0.08 | 24 | 1e-06 | 1.80 | 3.67 | 11.8 | 18.7 |
| std/bgk | dither bf16 | 2e-03 | 0.08 | 48 | 1e-06 | 2.29 | 4.64 | 7.0 | - |
| std/bgk | dither bf16 | 2e-03 | 0.04 | 16 | 1e-06 | 1.80 | 3.67 | 11.3 | 8.93 |
| std/bgk | dither bf16 | 2e-03 | 0.04 | 24 | 1e-06 | 2.29 | 4.64 | 10.0 | 44.8 |
| std/bgk | dither bf16 | 2e-03 | 0.04 | 48 | 1e-06 | 3.67 | 5.88 | 11.4 | 82.2 |
| std/bgk | dither bf16 | 2e-03 | 0.02 | 16 | 1e-06 | 2.55 | 5.81 | 6.1 | - |
| std/bgk | dither bf16 | 2e-03 | 0.02 | 24 | 1e-06 | 3.14 | 7.13 | 4.1 | - |
| std/bgk | dither bf16 | 2e-03 | 0.02 | 48 | 1e-06 | - | - | - | 0.813 |
| std/bgk | dither bf16 | 2e-03 | 0.01 | 16 | 8e-07 | 7.13 | - | -0.3 | 0.283 |
| std/bgk | dither bf16 | 2e-03 | 0.01 | 24 | 8e-07 | - | - | - | 0.435 |
| std/bgk | dither bf16 | 2e-03 | 0.01 | 48 | 1e-06 | - | - | - | 0.661 |
| std/bgk | dither bf16 | 2e-04 | 0.08 | 16 | 1e-06 | 1.43 | 2.90 | 14.7 | 19.6 |
| std/bgk | dither bf16 | 2e-04 | 0.08 | 24 | 9e-07 | 1.43 | 2.89 | 14.2 | 7.11 |
| std/bgk | dither bf16 | 2e-04 | 0.08 | 48 | 1e-06 | 1.80 | 3.67 | 12.2 | 6.71 |
| std/bgk | dither bf16 | 2e-04 | 0.04 | 16 | 1e-06 | 1.43 | 3.67 | 11.1 | 77.8 |
| std/bgk | dither bf16 | 2e-04 | 0.04 | 24 | 1e-06 | 1.80 | 3.67 | 11.7 | 26.2 |
| std/bgk | dither bf16 | 2e-04 | 0.04 | 48 | 1e-06 | 1.80 | 3.67 | 8.3 | - |
| std/bgk | dither bf16 | 2e-04 | 0.02 | 16 | 9e-07 | 1.38 | 3.14 | 12.7 | 16.4 |
| std/bgk | dither bf16 | 2e-04 | 0.02 | 24 | 1e-06 | 1.69 | 3.14 | 17.0 | 31.1 |
| std/bgk | dither bf16 | 2e-04 | 0.02 | 48 | 1e-06 | 2.08 | 3.85 | 8.2 | - |
| std/bgk | dither bf16 | 2e-04 | 0.01 | 16 | 8e-07 | 1.38 | 3.85 | 8.4 | - |
| std/bgk | dither bf16 | 2e-04 | 0.01 | 24 | 8e-07 | 1.69 | 3.14 | 18.7 | 190 |
| std/bgk | dither bf16 | 2e-04 | 0.01 | 48 | 1e-06 | 2.55 | 3.85 | 7.4 | - |
| std/bgk | dither bf16 | 2e-05 | 0.08 | 16 | 1e-06 | 1.80 | 3.67 | 12.8 | 11.9 |
| std/bgk | dither bf16 | 2e-05 | 0.08 | 24 | 1e-06 | 1.43 | 2.89 | 14.3 | 15.7 |
| std/bgk | dither bf16 | 2e-05 | 0.08 | 48 | 1e-06 | 1.80 | 3.67 | 15.0 | 103 |
| std/bgk | dither bf16 | 2e-05 | 0.04 | 16 | 1e-06 | 1.80 | 3.67 | 12.1 | 102 |
| std/bgk | dither bf16 | 2e-05 | 0.04 | 24 | 1e-06 | 1.80 | 2.90 | 13.4 | 0.0587 |
| std/bgk | dither bf16 | 2e-05 | 0.04 | 48 | 1e-06 | 1.80 | 2.89 | 19.4 | 15.2 |
| std/bgk | dither bf16 | 2e-05 | 0.02 | 16 | 1e-06 | 1.38 | 3.14 | 18.0 | 2.07e+03 |
| std/bgk | dither bf16 | 2e-05 | 0.02 | 24 | 9e-07 | 1.69 | 3.85 | 10.0 | - |
| std/bgk | dither bf16 | 2e-05 | 0.02 | 48 | 1e-06 | 2.08 | 3.14 | 22.4 | 31.7 |
| std/bgk | dither bf16 | 2e-05 | 0.01 | 16 | 7e-07 | 1.69 | 3.14 | 17.2 | 81.2 |
| std/bgk | dither bf16 | 2e-05 | 0.01 | 24 | 8e-07 | 1.69 | 3.14 | 19.6 | 318 |
| std/bgk | dither bf16 | 2e-05 | 0.01 | 48 | 1e-06 | 1.69 | 3.14 | 8.9 | - |
| std/bgk | dither bf16 | 2e-06 | 0.08 | 16 | 1e-06 | 1.80 | 3.67 | 9.7 | 1.82 |
| std/bgk | dither bf16 | 2e-06 | 0.08 | 24 | 1e-06 | 1.43 | 2.89 | 14.3 | 5.21 |
| std/bgk | dither bf16 | 2e-06 | 0.08 | 48 | 1e-06 | 1.80 | 2.90 | 21.7 | 9.28 |
| std/bgk | dither bf16 | 2e-06 | 0.04 | 16 | 1e-06 | 1.43 | 3.67 | 9.4 | 11.4 |
| std/bgk | dither bf16 | 2e-06 | 0.04 | 24 | 1e-06 | 1.80 | 3.67 | 12.1 | 22.5 |
| std/bgk | dither bf16 | 2e-06 | 0.04 | 48 | 1e-06 | 2.29 | 3.67 | 9.2 | - |
| std/bgk | dither bf16 | 2e-06 | 0.02 | 16 | 1e-06 | 1.69 | 3.14 | 14.2 | 28.6 |
| std/bgk | dither bf16 | 2e-06 | 0.02 | 24 | 9e-07 | 1.38 | 3.14 | 15.9 | 107 |
| std/bgk | dither bf16 | 2e-06 | 0.02 | 48 | 1e-06 | 1.69 | 3.14 | 9.4 | - |
| std/bgk | dither bf16 | 2e-06 | 0.01 | 16 | 9e-07 | 1.38 | 3.14 | 13.5 | 33.4 |
| std/bgk | dither bf16 | 2e-06 | 0.01 | 24 | 8e-07 | 1.69 | 3.14 | 17.5 | 104 |
| std/bgk | dither bf16 | 2e-06 | 0.01 | 48 | 1e-06 | 1.69 | 3.14 | 9.4 | - |
| std/bgk | dither fp16 | 2e-02 | 0.08 | 16 | 2e-08 | - | - | - | 0.00513 |
| std/bgk | dither fp16 | 2e-02 | 0.08 | 24 | 2e-08 | - | - | - | 0.0306 |
| std/bgk | dither fp16 | 2e-02 | 0.08 | 48 | 2e-08 | - | - | - | 0.176 |
| std/bgk | dither fp16 | 2e-02 | 0.04 | 16 | 2e-08 | - | - | - | 2.66e-05 |
| std/bgk | dither fp16 | 2e-02 | 0.04 | 24 | 2e-08 | - | - | - | 0.00094 |
| std/bgk | dither fp16 | 2e-02 | 0.04 | 48 | 2e-08 | - | - | - | 0.0312 |
| std/bgk | dither fp16 | 2e-02 | 0.02 | 16 | 1e-08 | - | - | - | 0.00179 |
| std/bgk | dither fp16 | 2e-02 | 0.02 | 24 | 2e-08 | - | - | - | 0.0152 |
| std/bgk | dither fp16 | 2e-02 | 0.02 | 48 | 2e-08 | - | - | - | 0.125 |
| std/bgk | dither fp16 | 2e-02 | 0.01 | 16 | 2e-08 | - | - | - | 3.25e-06 |
| std/bgk | dither fp16 | 2e-02 | 0.01 | 24 | 2e-08 | - | - | - | 0.000233 |
| std/bgk | dither fp16 | 2e-02 | 0.01 | 48 | 2e-08 | - | - | - | 0.0156 |
| std/bgk | dither fp16 | 2e-03 | 0.08 | 16 | 2e-08 | 1.43 | 3.67 | 10.7 | 3.7 |
| std/bgk | dither fp16 | 2e-03 | 0.08 | 24 | 2e-08 | 2.29 | 4.64 | 10.3 | 8.69 |
| std/bgk | dither fp16 | 2e-03 | 0.08 | 48 | 2e-08 | 2.29 | 4.64 | 11.0 | 8.4 |
| std/bgk | dither fp16 | 2e-03 | 0.04 | 16 | 2e-08 | 1.80 | 4.64 | 9.4 | 19.6 |
| std/bgk | dither fp16 | 2e-03 | 0.04 | 24 | 2e-08 | 2.29 | 4.64 | 10.8 | 19.4 |
| std/bgk | dither fp16 | 2e-03 | 0.04 | 48 | 2e-08 | 3.67 | 7.44 | 4.6 | - |
| std/bgk | dither fp16 | 2e-03 | 0.02 | 16 | 2e-08 | 2.08 | 5.81 | 8.9 | 339 |
| std/bgk | dither fp16 | 2e-03 | 0.02 | 24 | 2e-08 | 3.14 | 7.13 | 7.8 | 363 |
| std/bgk | dither fp16 | 2e-03 | 0.02 | 48 | 2e-08 | - | - | - | 0.813 |
| std/bgk | dither fp16 | 2e-03 | 0.01 | 16 | 2e-08 | - | - | - | 0.282 |
| std/bgk | dither fp16 | 2e-03 | 0.01 | 24 | 2e-08 | - | - | - | 0.434 |
| std/bgk | dither fp16 | 2e-03 | 0.01 | 48 | 2e-08 | - | - | - | 0.661 |
| std/bgk | dither fp16 | 2e-04 | 0.08 | 16 | 2e-08 | 1.43 | 3.67 | 10.2 | 2.94 |
| std/bgk | dither fp16 | 2e-04 | 0.08 | 24 | 2e-08 | 1.80 | 3.67 | 13.9 | 47.8 |
| std/bgk | dither fp16 | 2e-04 | 0.08 | 48 | 2e-08 | 1.80 | 3.67 | 14.1 | 18.3 |
| std/bgk | dither fp16 | 2e-04 | 0.04 | 16 | 2e-08 | 1.43 | 3.67 | 11.5 | 16.8 |
| std/bgk | dither fp16 | 2e-04 | 0.04 | 24 | 2e-08 | 1.43 | 3.67 | 13.5 | 45.7 |
| std/bgk | dither fp16 | 2e-04 | 0.04 | 48 | 2e-08 | 1.80 | 3.67 | 15.3 | 12.9 |
| std/bgk | dither fp16 | 2e-04 | 0.02 | 16 | 1e-08 | 1.69 | 3.85 | 11.4 | 4.79 |
| std/bgk | dither fp16 | 2e-04 | 0.02 | 24 | 2e-08 | 1.69 | 3.85 | 13.0 | 22.1 |
| std/bgk | dither fp16 | 2e-04 | 0.02 | 48 | 2e-08 | 2.08 | 4.73 | 8.3 | - |
| std/bgk | dither fp16 | 2e-04 | 0.01 | 16 | 2e-08 | 1.38 | 3.85 | 14.0 | 1.28e+03 |
| std/bgk | dither fp16 | 2e-04 | 0.01 | 24 | 2e-08 | 1.69 | 3.85 | 13.7 | 36.3 |
| std/bgk | dither fp16 | 2e-04 | 0.01 | 48 | 2e-08 | 2.55 | 4.73 | 7.4 | - |
| std/bgk | dither fp16 | 2e-05 | 0.08 | 16 | 2e-08 | 1.80 | 3.67 | 14.2 | 32.8 |
| std/bgk | dither fp16 | 2e-05 | 0.08 | 24 | 2e-08 | 1.80 | 3.67 | 14.3 | 17.5 |
| std/bgk | dither fp16 | 2e-05 | 0.08 | 48 | 2e-08 | 1.80 | 3.67 | 12.9 | 2.44 |
| std/bgk | dither fp16 | 2e-05 | 0.04 | 16 | 2e-08 | 1.80 | 3.67 | 13.3 | 10.3 |
| std/bgk | dither fp16 | 2e-05 | 0.04 | 24 | 2e-08 | 1.80 | 3.67 | 14.6 | 60.5 |
| std/bgk | dither fp16 | 2e-05 | 0.04 | 48 | 2e-08 | 1.80 | 3.67 | 15.7 | 51.8 |
| std/bgk | dither fp16 | 2e-05 | 0.02 | 16 | 1e-08 | 1.38 | 3.85 | 10.3 | 18.2 |
| std/bgk | dither fp16 | 2e-05 | 0.02 | 24 | 2e-08 | 1.69 | 3.85 | 9.1 | - |
| std/bgk | dither fp16 | 2e-05 | 0.02 | 48 | 2e-08 | 2.08 | 3.85 | 15.4 | 4.68 |
| std/bgk | dither fp16 | 2e-05 | 0.01 | 16 | 2e-08 | 1.38 | 3.85 | 8.5 | - |
| std/bgk | dither fp16 | 2e-05 | 0.01 | 24 | 1e-08 | 1.69 | 3.85 | 8.4 | - |
| std/bgk | dither fp16 | 2e-05 | 0.01 | 48 | 2e-08 | 2.08 | 3.85 | 9.0 | - |
| std/bgk | dither fp16 | 2e-06 | 0.08 | 16 | 2e-08 | 1.80 | 3.67 | 11.2 | 0.252 |
| std/bgk | dither fp16 | 2e-06 | 0.08 | 24 | 2e-08 | 1.43 | 3.67 | 10.7 | 6.83 |
| std/bgk | dither fp16 | 2e-06 | 0.08 | 48 | 2e-08 | 1.80 | 3.67 | 16.0 | 86.9 |
| std/bgk | dither fp16 | 2e-06 | 0.04 | 16 | 2e-08 | 1.43 | 3.67 | 11.5 | 16 |
| std/bgk | dither fp16 | 2e-06 | 0.04 | 24 | 2e-08 | 1.43 | 3.67 | 12.2 | 29.3 |
| std/bgk | dither fp16 | 2e-06 | 0.04 | 48 | 2e-08 | 1.80 | 3.67 | 17.4 | 73.9 |
| std/bgk | dither fp16 | 2e-06 | 0.02 | 16 | 1e-08 | 1.38 | 3.85 | 10.4 | 20.7 |
| std/bgk | dither fp16 | 2e-06 | 0.02 | 24 | 2e-08 | 1.69 | 3.85 | 9.0 | - |
| std/bgk | dither fp16 | 2e-06 | 0.02 | 48 | 2e-08 | 1.69 | 3.85 | 9.4 | - |
| std/bgk | dither fp16 | 2e-06 | 0.01 | 16 | 2e-08 | 1.38 | 3.85 | 8.6 | - |
| std/bgk | dither fp16 | 2e-06 | 0.01 | 24 | 2e-08 | 1.69 | 3.85 | 9.1 | - |
| std/bgk | dither fp16 | 2e-06 | 0.01 | 48 | 2e-08 | 1.69 | 3.85 | 9.3 | - |
| std/bgk | exact bf16 | 2e-02 | 0.08 | 16 | 1e-16 | - | - | - | 0.0051 |
| std/bgk | exact bf16 | 2e-02 | 0.08 | 24 | 3e-16 | - | - | - | 0.0305 |
| std/bgk | exact bf16 | 2e-02 | 0.08 | 48 | 0 | - | - | - | 0.176 |
| std/bgk | exact bf16 | 2e-02 | 0.04 | 16 | 1e-16 | - | - | - | 2.64e-05 |
| std/bgk | exact bf16 | 2e-02 | 0.04 | 24 | 1e-16 | - | - | - | 0.000935 |
| std/bgk | exact bf16 | 2e-02 | 0.04 | 48 | 3e-16 | - | - | - | 0.0311 |
| std/bgk | exact bf16 | 2e-02 | 0.02 | 16 | 1e-16 | - | - | - | 0.00178 |
| std/bgk | exact bf16 | 2e-02 | 0.02 | 24 | 3e-16 | - | - | - | 0.0152 |
| std/bgk | exact bf16 | 2e-02 | 0.02 | 48 | 3e-16 | - | - | - | 0.125 |
| std/bgk | exact bf16 | 2e-02 | 0.01 | 16 | 1e-16 | - | - | - | 3.21e-06 |
| std/bgk | exact bf16 | 2e-02 | 0.01 | 24 | 1e-16 | - | - | - | 0.000232 |
| std/bgk | exact bf16 | 2e-02 | 0.01 | 48 | 3e-16 | - | - | - | 0.0155 |
| std/bgk | exact bf16 | 2e-03 | 0.08 | 16 | 1e-16 | - | - | - | 0.586 |
| std/bgk | exact bf16 | 2e-03 | 0.08 | 24 | 3e-16 | - | - | - | 0.704 |
| std/bgk | exact bf16 | 2e-03 | 0.08 | 48 | 0 | - | - | - | 0.841 |
| std/bgk | exact bf16 | 2e-03 | 0.04 | 16 | 1e-16 | - | - | - | 0.348 |
| std/bgk | exact bf16 | 2e-03 | 0.04 | 24 | 1e-16 | - | - | - | 0.499 |
| std/bgk | exact bf16 | 2e-03 | 0.04 | 48 | 3e-16 | - | - | - | 0.708 |
| std/bgk | exact bf16 | 2e-03 | 0.02 | 16 | 1e-16 | - | - | - | 0.528 |
| std/bgk | exact bf16 | 2e-03 | 0.02 | 24 | 3e-16 | - | - | - | 0.657 |
| std/bgk | exact bf16 | 2e-03 | 0.02 | 48 | 3e-16 | - | - | - | 0.813 |
| std/bgk | exact bf16 | 2e-03 | 0.01 | 16 | 1e-16 | - | - | - | 0.283 |
| std/bgk | exact bf16 | 2e-03 | 0.01 | 24 | 1e-16 | - | - | - | 0.435 |
| std/bgk | exact bf16 | 2e-03 | 0.01 | 48 | 3e-16 | - | - | - | 0.661 |
| std/bgk | exact bf16 | 2e-04 | 0.08 | 16 | 1e-16 | - | - | - | 0.937 |
| std/bgk | exact bf16 | 2e-04 | 0.08 | 24 | 3e-16 | - | - | - | 0.961 |
| std/bgk | exact bf16 | 2e-04 | 0.08 | 48 | 0 | - | - | - | 0.982 |
| std/bgk | exact bf16 | 2e-04 | 0.04 | 16 | 1e-16 | - | - | - | 0.889 |
| std/bgk | exact bf16 | 2e-04 | 0.04 | 24 | 1e-16 | - | - | - | 0.928 |
| std/bgk | exact bf16 | 2e-04 | 0.04 | 48 | 3e-16 | - | - | - | 0.965 |
| std/bgk | exact bf16 | 2e-04 | 0.02 | 16 | 1e-16 | - | - | - | 0.927 |
| std/bgk | exact bf16 | 2e-04 | 0.02 | 24 | 3e-16 | - | - | - | 0.954 |
| std/bgk | exact bf16 | 2e-04 | 0.02 | 48 | 3e-16 | - | - | - | 0.978 |
| std/bgk | exact bf16 | 2e-04 | 0.01 | 16 | 1e-16 | - | - | - | 0.871 |
| std/bgk | exact bf16 | 2e-04 | 0.01 | 24 | 1e-16 | - | - | - | 0.915 |
| std/bgk | exact bf16 | 2e-04 | 0.01 | 48 | 3e-16 | - | - | - | 0.958 |
| std/bgk | exact bf16 | 2e-05 | 0.08 | 16 | 1e-16 | - | - | - | 0.974 |
| std/bgk | exact bf16 | 2e-05 | 0.08 | 24 | 3e-16 | - | - | - | 0.989 |
| std/bgk | exact bf16 | 2e-05 | 0.08 | 48 | 0 | - | - | - | 0.997 |
| std/bgk | exact bf16 | 2e-05 | 0.04 | 16 | 1e-16 | - | - | - | 0.979 |
| std/bgk | exact bf16 | 2e-05 | 0.04 | 24 | 1e-16 | - | - | - | 0.987 |
| std/bgk | exact bf16 | 2e-05 | 0.04 | 48 | 3e-16 | - | - | - | 0.995 |
| std/bgk | exact bf16 | 2e-05 | 0.02 | 16 | 1e-16 | - | - | - | 0.987 |
| std/bgk | exact bf16 | 2e-05 | 0.02 | 24 | 3e-16 | - | - | - | 0.988 |
| std/bgk | exact bf16 | 2e-05 | 0.02 | 48 | 3e-16 | - | - | - | 0.996 |
| std/bgk | exact bf16 | 2e-05 | 0.01 | 16 | 1e-16 | - | - | - | 0.976 |
| std/bgk | exact bf16 | 2e-05 | 0.01 | 24 | 1e-16 | - | - | - | 0.987 |
| std/bgk | exact bf16 | 2e-05 | 0.01 | 48 | 3e-16 | - | - | - | 0.995 |
| std/bgk | exact bf16 | 2e-06 | 0.08 | 16 | 1e-16 | - | - | - | 0.976 |
| std/bgk | exact bf16 | 2e-06 | 0.08 | 24 | 3e-16 | - | - | - | 0.991 |
| std/bgk | exact bf16 | 2e-06 | 0.08 | 48 | 0 | - | - | - | 0.997 |
| std/bgk | exact bf16 | 2e-06 | 0.04 | 16 | 1e-16 | - | - | - | 0.992 |
| std/bgk | exact bf16 | 2e-06 | 0.04 | 24 | 1e-16 | - | - | - | 0.992 |
| std/bgk | exact bf16 | 2e-06 | 0.04 | 48 | 3e-16 | - | - | - | 0.998 |
| std/bgk | exact bf16 | 2e-06 | 0.02 | 16 | 1e-16 | - | - | - | 0.997 |
| std/bgk | exact bf16 | 2e-06 | 0.02 | 24 | 3e-16 | - | - | - | 0.989 |
| std/bgk | exact bf16 | 2e-06 | 0.02 | 48 | 3e-16 | - | - | - | 0.997 |
| std/bgk | exact bf16 | 2e-06 | 0.01 | 16 | 1e-16 | - | - | - | 0.99 |
| std/bgk | exact bf16 | 2e-06 | 0.01 | 24 | 1e-16 | - | - | - | 0.996 |
| std/bgk | exact bf16 | 2e-06 | 0.01 | 48 | 3e-16 | - | - | - | 0.999 |
| std/l4 | dither bf16 | 2e-02 | 0.08 | 16 | 1e-06 | 7.45 | - | -0.0 | 0.00568 |
| std/l4 | dither bf16 | 2e-02 | 0.08 | 24 | 1e-06 | - | - | - | 0.0315 |
| std/l4 | dither bf16 | 2e-02 | 0.08 | 48 | 1e-06 | - | - | - | 0.177 |
| std/l4 | dither bf16 | 2e-02 | 0.04 | 16 | 1e-06 | - | - | - | 3.32e-05 |
| std/l4 | dither bf16 | 2e-02 | 0.04 | 24 | 1e-06 | - | - | - | 0.001 |
| std/l4 | dither bf16 | 2e-02 | 0.04 | 48 | 1e-06 | - | - | - | 0.0313 |
| std/l4 | dither bf16 | 2e-02 | 0.02 | 16 | 1e-06 | - | - | - | 0.00204 |
| std/l4 | dither bf16 | 2e-02 | 0.02 | 24 | 1e-06 | - | - | - | 0.0158 |
| std/l4 | dither bf16 | 2e-02 | 0.02 | 48 | 1e-06 | - | - | - | 0.125 |
| std/l4 | dither bf16 | 2e-02 | 0.01 | 16 | 8e-07 | - | - | - | 4.23e-06 |
| std/l4 | dither bf16 | 2e-02 | 0.01 | 24 | 8e-07 | - | - | - | 0.000251 |
| std/l4 | dither bf16 | 2e-02 | 0.01 | 48 | 1e-06 | - | - | - | 0.0157 |
| std/l4 | dither bf16 | 2e-03 | 0.08 | 16 | 1e-06 | 2.90 | 7.45 | 5.2 | 54.2 |
| std/l4 | dither bf16 | 2e-03 | 0.08 | 24 | 1e-06 | 2.89 | 9.43 | 3.3 | 13.4 |
| std/l4 | dither bf16 | 2e-03 | 0.08 | 48 | 1e-06 | 1.43 | 3.67 | 11.0 | 14.7 |
| std/l4 | dither bf16 | 2e-03 | 0.04 | 16 | 1e-06 | 3.67 | 9.43 | 2.5 | - |
| std/l4 | dither bf16 | 2e-03 | 0.04 | 24 | 1e-06 | 2.90 | 7.44 | 2.1 | - |
| std/l4 | dither bf16 | 2e-03 | 0.04 | 48 | 1e-06 | 1.12 | 2.89 | 15.6 | 82.6 |
| std/l4 | dither bf16 | 2e-03 | 0.02 | 16 | 1e-06 | 3.14 | 8.75 | 4.5 | 95.1 |
| std/l4 | dither bf16 | 2e-03 | 0.02 | 24 | 1e-06 | 2.08 | 5.81 | 6.7 | 39.5 |
| std/l4 | dither bf16 | 2e-03 | 0.02 | 48 | 1e-06 | 0.92 | 2.08 | 24.7 | 58 |
| std/l4 | dither bf16 | 2e-03 | 0.01 | 16 | 8e-07 | 2.55 | 8.75 | 2.2 | - |
| std/l4 | dither bf16 | 2e-03 | 0.01 | 24 | 8e-07 | 2.08 | 5.81 | 5.2 | - |
| std/l4 | dither bf16 | 2e-03 | 0.01 | 48 | 1e-06 | 0.75 | 2.08 | 9.0 | - |
| std/l4 | dither bf16 | 2e-04 | 0.08 | 16 | 1e-06 | 2.90 | 7.45 | 4.5 | 4.82 |
| std/l4 | dither bf16 | 2e-04 | 0.08 | 24 | 9e-07 | 2.89 | 9.43 | 2.1 | - |
| std/l4 | dither bf16 | 2e-04 | 0.08 | 48 | 1e-06 | 1.80 | 9.43 | 0.6 | - |
| std/l4 | dither bf16 | 2e-04 | 0.04 | 16 | 1e-06 | 3.67 | 9.43 | 2.6 | - |
| std/l4 | dither bf16 | 2e-04 | 0.04 | 24 | 1e-06 | 3.67 | 9.43 | 2.2 | - |
| std/l4 | dither bf16 | 2e-04 | 0.04 | 48 | 1e-06 | 2.89 | 7.44 | 1.0 | - |
| std/l4 | dither bf16 | 2e-04 | 0.02 | 16 | 9e-07 | 3.14 | 7.13 | 5.9 | 38.2 |
| std/l4 | dither bf16 | 2e-04 | 0.02 | 24 | 1e-06 | 3.85 | 8.75 | 5.2 | 14.6 |
| std/l4 | dither bf16 | 2e-04 | 0.02 | 48 | 1e-06 | 2.55 | 5.81 | 8.5 | 18.1 |
| std/l4 | dither bf16 | 2e-04 | 0.01 | 16 | 8e-07 | 2.55 | 7.13 | 2.7 | - |
| std/l4 | dither bf16 | 2e-04 | 0.01 | 24 | 8e-07 | 3.85 | 10.75 | 2.1 | - |
| std/l4 | dither bf16 | 2e-04 | 0.01 | 48 | 1e-06 | 2.08 | 4.73 | 2.6 | - |
| std/l4 | dither bf16 | 2e-05 | 0.08 | 16 | 1e-06 | 2.90 | 7.45 | 4.1 | 6.6 |
| std/l4 | dither bf16 | 2e-05 | 0.08 | 24 | 1e-06 | 3.67 | 9.43 | 4.0 | 14.1 |
| std/l4 | dither bf16 | 2e-05 | 0.08 | 48 | 1e-06 | 2.29 | 9.43 | 3.4 | 15.9 |
| std/l4 | dither bf16 | 2e-05 | 0.04 | 16 | 1e-06 | 2.90 | 7.45 | 4.9 | 9.41 |
| std/l4 | dither bf16 | 2e-05 | 0.04 | 24 | 1e-06 | 2.90 | 9.43 | 1.9 | - |
| std/l4 | dither bf16 | 2e-05 | 0.04 | 48 | 1e-06 | 2.29 | 9.43 | 0.6 | - |
| std/l4 | dither bf16 | 2e-05 | 0.02 | 16 | 1e-06 | 2.55 | 7.13 | 2.9 | - |
| std/l4 | dither bf16 | 2e-05 | 0.02 | 24 | 9e-07 | 3.85 | 8.75 | 4.7 | 8.12 |
| std/l4 | dither bf16 | 2e-05 | 0.02 | 48 | 1e-06 | 3.14 | 10.75 | 0.9 | - |
| std/l4 | dither bf16 | 2e-05 | 0.01 | 16 | 7e-07 | 3.14 | 8.75 | 2.7 | - |
| std/l4 | dither bf16 | 2e-05 | 0.01 | 24 | 8e-07 | 3.85 | 8.75 | 2.3 | - |
| std/l4 | dither bf16 | 2e-05 | 0.01 | 48 | 1e-06 | 4.73 | 10.75 | 1.2 | - |
| std/l4 | dither bf16 | 2e-06 | 0.08 | 16 | 1e-06 | 3.67 | 7.45 | 5.8 | 12.6 |
| std/l4 | dither bf16 | 2e-06 | 0.08 | 24 | 1e-06 | 2.89 | 11.94 | 1.4 | - |
| std/l4 | dither bf16 | 2e-06 | 0.08 | 48 | 1e-06 | 2.90 | 7.44 | 4.6 | 2.06 |
| std/l4 | dither bf16 | 2e-06 | 0.04 | 16 | 1e-06 | 2.90 | 9.43 | 2.5 | - |
| std/l4 | dither bf16 | 2e-06 | 0.04 | 24 | 1e-06 | 2.90 | 9.43 | 2.1 | - |
| std/l4 | dither bf16 | 2e-06 | 0.04 | 48 | 1e-06 | 2.89 | 11.94 | 0.8 | - |
| std/l4 | dither bf16 | 2e-06 | 0.02 | 16 | 1e-06 | 2.55 | 7.13 | 2.8 | - |
| std/l4 | dither bf16 | 2e-06 | 0.02 | 24 | 9e-07 | 3.14 | 8.75 | 2.1 | - |
| std/l4 | dither bf16 | 2e-06 | 0.02 | 48 | 1e-06 | 2.08 | 10.75 | 0.7 | - |
| std/l4 | dither bf16 | 2e-06 | 0.01 | 16 | 9e-07 | 2.55 | 7.13 | 2.9 | - |
| std/l4 | dither bf16 | 2e-06 | 0.01 | 24 | 8e-07 | 3.14 | 8.75 | 2.2 | - |
| std/l4 | dither bf16 | 2e-06 | 0.01 | 48 | 1e-06 | 3.14 | 10.75 | 0.7 | - |
| std/l4 | dither fp16 | 2e-02 | 0.08 | 16 | 2e-08 | 7.45 | - | -0.0 | 0.00588 |
| std/l4 | dither fp16 | 2e-02 | 0.08 | 24 | 2e-08 | - | - | - | 0.0318 |
| std/l4 | dither fp16 | 2e-02 | 0.08 | 48 | 2e-08 | - | - | - | 0.177 |
| std/l4 | dither fp16 | 2e-02 | 0.04 | 16 | 2e-08 | - | - | - | 3.5e-05 |
| std/l4 | dither fp16 | 2e-02 | 0.04 | 24 | 2e-08 | - | - | - | 0.00102 |
| std/l4 | dither fp16 | 2e-02 | 0.04 | 48 | 2e-08 | - | - | - | 0.0315 |
| std/l4 | dither fp16 | 2e-02 | 0.02 | 16 | 1e-08 | - | - | - | 0.00211 |
| std/l4 | dither fp16 | 2e-02 | 0.02 | 24 | 2e-08 | - | - | - | 0.016 |
| std/l4 | dither fp16 | 2e-02 | 0.02 | 48 | 2e-08 | - | - | - | 0.125 |
| std/l4 | dither fp16 | 2e-02 | 0.01 | 16 | 2e-08 | - | - | - | 4.51e-06 |
| std/l4 | dither fp16 | 2e-02 | 0.01 | 24 | 2e-08 | - | - | - | 0.000257 |
| std/l4 | dither fp16 | 2e-02 | 0.01 | 48 | 2e-08 | - | - | - | 0.0158 |
| std/l4 | dither fp16 | 2e-03 | 0.08 | 16 | 2e-08 | 2.90 | 9.43 | 3.8 | 3.97 |
| std/l4 | dither fp16 | 2e-03 | 0.08 | 24 | 2e-08 | 4.64 | 15.12 | 1.8 | - |
| std/l4 | dither fp16 | 2e-03 | 0.08 | 48 | 2e-08 | 19.14 | 49.24 | 0.5 | - |
| std/l4 | dither fp16 | 2e-03 | 0.04 | 16 | 2e-08 | 4.64 | 11.94 | 3.7 | 8.64 |
| std/l4 | dither fp16 | 2e-03 | 0.04 | 24 | 2e-08 | 5.88 | 19.14 | 1.4 | - |
| std/l4 | dither fp16 | 2e-03 | 0.04 | 48 | 2e-08 | 24.25 | 100.00 | 0.2 | - |
| std/l4 | dither fp16 | 2e-03 | 0.02 | 16 | 2e-08 | 3.14 | 13.20 | 1.7 | - |
| std/l4 | dither fp16 | 2e-03 | 0.02 | 24 | 2e-08 | 8.75 | 30.00 | 0.7 | - |
| std/l4 | dither fp16 | 2e-03 | 0.02 | 48 | 2e-08 | - | - | - | 0.813 |
| std/l4 | dither fp16 | 2e-03 | 0.01 | 16 | 2e-08 | 4.73 | - | 0.5 | 0.253 |
| std/l4 | dither fp16 | 2e-03 | 0.01 | 24 | 2e-08 | 19.90 | - | 0.1 | 0.438 |
| std/l4 | dither fp16 | 2e-03 | 0.01 | 48 | 2e-08 | - | - | - | 0.662 |
| std/l4 | dither fp16 | 2e-04 | 0.08 | 16 | 2e-08 | 2.90 | 9.43 | 3.8 | 14.9 |
| std/l4 | dither fp16 | 2e-04 | 0.08 | 24 | 2e-08 | 3.67 | 11.94 | 2.2 | - |
| std/l4 | dither fp16 | 2e-04 | 0.08 | 48 | 2e-08 | 3.67 | 15.12 | 0.9 | - |
| std/l4 | dither fp16 | 2e-04 | 0.04 | 16 | 2e-08 | 2.90 | 9.43 | 2.9 | - |
| std/l4 | dither fp16 | 2e-04 | 0.04 | 24 | 2e-08 | 3.67 | 11.94 | 3.3 | 14.6 |
| std/l4 | dither fp16 | 2e-04 | 0.04 | 48 | 2e-08 | 3.67 | 11.94 | 1.3 | - |
| std/l4 | dither fp16 | 2e-04 | 0.02 | 16 | 1e-08 | 2.55 | 8.75 | 2.9 | - |
| std/l4 | dither fp16 | 2e-04 | 0.02 | 24 | 2e-08 | 3.85 | 10.75 | 2.3 | - |
| std/l4 | dither fp16 | 2e-04 | 0.02 | 48 | 2e-08 | 2.55 | 8.75 | 1.9 | - |
| std/l4 | dither fp16 | 2e-04 | 0.01 | 16 | 2e-08 | 3.14 | 10.75 | 2.8 | - |
| std/l4 | dither fp16 | 2e-04 | 0.01 | 24 | 2e-08 | 3.85 | 13.20 | 1.6 | - |
| std/l4 | dither fp16 | 2e-04 | 0.01 | 48 | 2e-08 | 2.08 | 5.81 | 2.6 | - |
| std/l4 | dither fp16 | 2e-05 | 0.08 | 16 | 2e-08 | 2.90 | 9.43 | 4.5 | 79.1 |
| std/l4 | dither fp16 | 2e-05 | 0.08 | 24 | 2e-08 | 3.67 | 11.94 | 2.3 | - |
| std/l4 | dither fp16 | 2e-05 | 0.08 | 48 | 2e-08 | 3.67 | 15.12 | 2.5 | 23.1 |
| std/l4 | dither fp16 | 2e-05 | 0.04 | 16 | 2e-08 | 2.90 | 9.43 | 2.8 | - |
| std/l4 | dither fp16 | 2e-05 | 0.04 | 24 | 2e-08 | 2.90 | 11.94 | 2.3 | - |
| std/l4 | dither fp16 | 2e-05 | 0.04 | 48 | 2e-08 | 2.89 | 15.12 | 0.9 | - |
| std/l4 | dither fp16 | 2e-05 | 0.02 | 16 | 1e-08 | 2.08 | 8.75 | 2.8 | - |
| std/l4 | dither fp16 | 2e-05 | 0.02 | 24 | 2e-08 | 3.14 | 10.75 | 2.1 | - |
| std/l4 | dither fp16 | 2e-05 | 0.02 | 48 | 2e-08 | 2.55 | 16.20 | 1.0 | - |
| std/l4 | dither fp16 | 2e-05 | 0.01 | 16 | 2e-08 | 2.55 | 8.75 | 2.9 | - |
| std/l4 | dither fp16 | 2e-05 | 0.01 | 24 | 1e-08 | 3.14 | 10.75 | 2.0 | - |
| std/l4 | dither fp16 | 2e-05 | 0.01 | 48 | 2e-08 | 3.14 | 16.20 | 1.0 | - |
| std/l4 | dither fp16 | 2e-06 | 0.08 | 16 | 2e-08 | 2.90 | 9.43 | 3.7 | 8.05 |
| std/l4 | dither fp16 | 2e-06 | 0.08 | 24 | 2e-08 | 3.67 | 11.94 | 2.3 | - |
| std/l4 | dither fp16 | 2e-06 | 0.08 | 48 | 2e-08 | 2.90 | 15.12 | 2.4 | 31 |
| std/l4 | dither fp16 | 2e-06 | 0.04 | 16 | 2e-08 | 2.90 | 9.43 | 4.2 | 15.5 |
| std/l4 | dither fp16 | 2e-06 | 0.04 | 24 | 2e-08 | 3.67 | 11.94 | 2.2 | - |
| std/l4 | dither fp16 | 2e-06 | 0.04 | 48 | 2e-08 | 2.89 | 15.12 | 0.9 | - |
| std/l4 | dither fp16 | 2e-06 | 0.02 | 16 | 1e-08 | 3.14 | 10.75 | 3.4 | - |
| std/l4 | dither fp16 | 2e-06 | 0.02 | 24 | 2e-08 | 3.85 | 10.75 | 4.4 | 97.5 |
| std/l4 | dither fp16 | 2e-06 | 0.02 | 48 | 2e-08 | 3.14 | 16.20 | 1.0 | - |
| std/l4 | dither fp16 | 2e-06 | 0.01 | 16 | 2e-08 | 3.14 | 8.75 | 2.9 | - |
| std/l4 | dither fp16 | 2e-06 | 0.01 | 24 | 2e-08 | 3.14 | 10.75 | 2.1 | - |
| std/l4 | dither fp16 | 2e-06 | 0.01 | 48 | 2e-08 | 3.14 | 16.20 | 1.0 | - |
| std/l4 | exact bf16 | 2e-02 | 0.08 | 16 | 1e-16 | - | - | - | 0.00572 |
| std/l4 | exact bf16 | 2e-02 | 0.08 | 24 | 3e-16 | - | - | - | 0.0315 |
| std/l4 | exact bf16 | 2e-02 | 0.08 | 48 | 0 | - | - | - | 0.177 |
| std/l4 | exact bf16 | 2e-02 | 0.04 | 16 | 1e-16 | - | - | - | 3.32e-05 |
| std/l4 | exact bf16 | 2e-02 | 0.04 | 24 | 1e-16 | - | - | - | 0.001 |
| std/l4 | exact bf16 | 2e-02 | 0.04 | 48 | 3e-16 | - | - | - | 0.0313 |
| std/l4 | exact bf16 | 2e-02 | 0.02 | 16 | 1e-16 | - | - | - | 0.00204 |
| std/l4 | exact bf16 | 2e-02 | 0.02 | 24 | 3e-16 | - | - | - | 0.0158 |
| std/l4 | exact bf16 | 2e-02 | 0.02 | 48 | 3e-16 | - | - | - | 0.125 |
| std/l4 | exact bf16 | 2e-02 | 0.01 | 16 | 1e-16 | - | - | - | 4.23e-06 |
| std/l4 | exact bf16 | 2e-02 | 0.01 | 24 | 1e-16 | - | - | - | 0.000251 |
| std/l4 | exact bf16 | 2e-02 | 0.01 | 48 | 3e-16 | - | - | - | 0.0157 |
| std/l4 | exact bf16 | 2e-03 | 0.08 | 16 | 1e-16 | - | - | - | 0.737 |
| std/l4 | exact bf16 | 2e-03 | 0.08 | 24 | 3e-16 | - | - | - | 0.785 |
| std/l4 | exact bf16 | 2e-03 | 0.08 | 48 | 0 | - | - | - | 0.865 |
| std/l4 | exact bf16 | 2e-03 | 0.04 | 16 | 1e-16 | - | - | - | 0.682 |
| std/l4 | exact bf16 | 2e-03 | 0.04 | 24 | 1e-16 | - | - | - | 0.709 |
| std/l4 | exact bf16 | 2e-03 | 0.04 | 48 | 3e-16 | - | - | - | 0.786 |
| std/l4 | exact bf16 | 2e-03 | 0.02 | 16 | 1e-16 | - | - | - | 0.718 |
| std/l4 | exact bf16 | 2e-03 | 0.02 | 24 | 3e-16 | - | - | - | 0.763 |
| std/l4 | exact bf16 | 2e-03 | 0.02 | 48 | 3e-16 | - | - | - | 0.846 |
| std/l4 | exact bf16 | 2e-03 | 0.01 | 16 | 1e-16 | - | - | - | 0.675 |
| std/l4 | exact bf16 | 2e-03 | 0.01 | 24 | 1e-16 | - | - | - | 0.695 |
| std/l4 | exact bf16 | 2e-03 | 0.01 | 48 | 3e-16 | - | - | - | 0.763 |
| std/l4 | exact bf16 | 2e-04 | 0.08 | 16 | 1e-16 | - | - | - | 0.942 |
| std/l4 | exact bf16 | 2e-04 | 0.08 | 24 | 3e-16 | - | - | - | 0.962 |
| std/l4 | exact bf16 | 2e-04 | 0.08 | 48 | 0 | - | - | - | 0.982 |
| std/l4 | exact bf16 | 2e-04 | 0.04 | 16 | 1e-16 | - | - | - | 0.903 |
| std/l4 | exact bf16 | 2e-04 | 0.04 | 24 | 1e-16 | - | - | - | 0.934 |
| std/l4 | exact bf16 | 2e-04 | 0.04 | 48 | 3e-16 | - | - | - | 0.966 |
| std/l4 | exact bf16 | 2e-04 | 0.02 | 16 | 1e-16 | - | - | - | 0.934 |
| std/l4 | exact bf16 | 2e-04 | 0.02 | 24 | 3e-16 | - | - | - | 0.956 |
| std/l4 | exact bf16 | 2e-04 | 0.02 | 48 | 3e-16 | - | - | - | 0.979 |
| std/l4 | exact bf16 | 2e-04 | 0.01 | 16 | 1e-16 | - | - | - | 0.889 |
| std/l4 | exact bf16 | 2e-04 | 0.01 | 24 | 1e-16 | - | - | - | 0.923 |
| std/l4 | exact bf16 | 2e-04 | 0.01 | 48 | 3e-16 | - | - | - | 0.96 |
| std/l4 | exact bf16 | 2e-05 | 0.08 | 16 | 1e-16 | - | - | - | 0.991 |
| std/l4 | exact bf16 | 2e-05 | 0.08 | 24 | 3e-16 | - | - | - | 0.994 |
| std/l4 | exact bf16 | 2e-05 | 0.08 | 48 | 0 | - | - | - | 0.997 |
| std/l4 | exact bf16 | 2e-05 | 0.04 | 16 | 1e-16 | - | - | - | 0.984 |
| std/l4 | exact bf16 | 2e-05 | 0.04 | 24 | 1e-16 | - | - | - | 0.989 |
| std/l4 | exact bf16 | 2e-05 | 0.04 | 48 | 3e-16 | - | - | - | 0.995 |
| std/l4 | exact bf16 | 2e-05 | 0.02 | 16 | 1e-16 | - | - | - | 0.989 |
| std/l4 | exact bf16 | 2e-05 | 0.02 | 24 | 3e-16 | - | - | - | 0.993 |
| std/l4 | exact bf16 | 2e-05 | 0.02 | 48 | 3e-16 | - | - | - | 0.997 |
| std/l4 | exact bf16 | 2e-05 | 0.01 | 16 | 1e-16 | - | - | - | 0.981 |
| std/l4 | exact bf16 | 2e-05 | 0.01 | 24 | 1e-16 | - | - | - | 0.988 |
| std/l4 | exact bf16 | 2e-05 | 0.01 | 48 | 3e-16 | - | - | - | 0.995 |
| std/l4 | exact bf16 | 2e-06 | 0.08 | 16 | 1e-16 | - | - | - | 0.999 |
| std/l4 | exact bf16 | 2e-06 | 0.08 | 24 | 3e-16 | - | - | - | 0.999 |
| std/l4 | exact bf16 | 2e-06 | 0.08 | 48 | 0 | - | - | - | 1 |
| std/l4 | exact bf16 | 2e-06 | 0.04 | 16 | 1e-16 | - | - | - | 0.998 |
| std/l4 | exact bf16 | 2e-06 | 0.04 | 24 | 1e-16 | - | - | - | 0.999 |
| std/l4 | exact bf16 | 2e-06 | 0.04 | 48 | 3e-16 | - | - | - | 0.999 |
| std/l4 | exact bf16 | 2e-06 | 0.02 | 16 | 1e-16 | - | - | - | 0.999 |
| std/l4 | exact bf16 | 2e-06 | 0.02 | 24 | 3e-16 | - | - | - | 0.999 |
| std/l4 | exact bf16 | 2e-06 | 0.02 | 48 | 3e-16 | - | - | - | 1 |
| std/l4 | exact bf16 | 2e-06 | 0.01 | 16 | 1e-16 | - | - | - | 0.998 |
| std/l4 | exact bf16 | 2e-06 | 0.01 | 24 | 1e-16 | - | - | - | 0.998 |
| std/l4 | exact bf16 | 2e-06 | 0.01 | 48 | 3e-16 | - | - | - | 0.999 |

## N_x = 1 columns, N_y = 24, U = 0.08, BF16 (fp64 alone 100 T_a; 16-bit 8 replicas 30 T_a)

| collision | 2 - omega | rounding | first non-finite (T_a) | replicas non-finite | A_end (fp64) or theta_rms (16-bit, finite replicas) | Eoth / Esig at end |
|---|---|---|---|---|---|---|
| irb/bgk | 2e-02 | fp64 | - | - | A = 0.0305 | 1.3e-08 |
| irb/bgk | 2e-02 | rne | - | 0/8 | theta = 0.212 | 0.00091 |
| irb/bgk | 2e-02 | sr | - | 0/8 | theta = 0.5 | 0.0013 |
| irb/bgk | 2e-03 | fp64 | - | - | A = 0.704 | 1.1e-08 |
| irb/bgk | 2e-03 | rne | 16.21 | 8/8 | theta = nan | nan |
| irb/bgk | 2e-03 | sr | - | 0/8 | theta = 0.594 | 0.013 |
| irb/bgk | 2e-04 | fp64 | - | - | A = 0.961 | 1.6e-07 |
| irb/bgk | 2e-04 | rne | 16.21 | 8/8 | theta = nan | nan |
| irb/bgk | 2e-04 | sr | 16.21 | 8/8 | theta = nan | nan |
| irb/bgk | 2e-05 | fp64 | - | - | A = 0.989 | 4e-07 |
| irb/bgk | 2e-05 | rne | 16.21 | 8/8 | theta = nan | nan |
| irb/bgk | 2e-05 | sr | 13.20 | 8/8 | theta = nan | nan |
| irb/bgk | 2e-06 | fp64 | - | - | A = 0.991 | 4.5e-07 |
| irb/bgk | 2e-06 | rne | 16.21 | 8/8 | theta = nan | nan |
| irb/bgk | 2e-06 | sr | 13.20 | 8/8 | theta = nan | nan |
| std/bgk | 2e-02 | fp64 | - | - | A = 0.0305 | 1.3e-08 |
| std/bgk | 2e-02 | rne | - | 0/8 | theta = 1.6 | 0.26 |
| std/bgk | 2e-02 | sr | - | 0/8 | theta = 1.83 | 0.051 |
| std/bgk | 2e-03 | fp64 | - | - | A = 0.704 | 1.1e-08 |
| std/bgk | 2e-03 | rne | 19.90 | 4/8 | theta = 2.52 | 0.33 |
| std/bgk | 2e-03 | sr | - | 0/8 | theta = 2.08 | 0.16 |
| std/bgk | 2e-04 | fp64 | - | - | A = 0.961 | 1.6e-07 |
| std/bgk | 2e-04 | rne | 16.21 | 7/8 | theta = 3.04 | 1.1 |
| std/bgk | 2e-04 | sr | 13.20 | 8/8 | theta = nan | nan |
| std/bgk | 2e-05 | fp64 | - | - | A = 0.989 | 4e-07 |
| std/bgk | 2e-05 | rne | 16.21 | 4/8 | theta = 1.74 | 0.63 |
| std/bgk | 2e-05 | sr | 16.21 | 8/8 | theta = nan | nan |
| std/bgk | 2e-06 | fp64 | - | - | A = 0.991 | 4.5e-07 |
| std/bgk | 2e-06 | rne | 16.21 | 6/8 | theta = 2.84 | 3.3 |
| std/bgk | 2e-06 | sr | 16.21 | 8/8 | theta = nan | nan |
| std/l4 | 2e-02 | fp64 | - | - | A = 0.0315 | 1.3e-08 |
| std/l4 | 2e-02 | rne | - | 0/8 | theta = 1.47 | 0.071 |
| std/l4 | 2e-02 | sr | - | 0/8 | theta = 1.26 | 0.0098 |
| std/l4 | 2e-03 | fp64 | - | - | A = 0.784 | 8e-05 |
| std/l4 | 2e-03 | rne | 3.14 | 8/8 | theta = nan | nan |
| std/l4 | 2e-03 | sr | 2.55 | 8/8 | theta = nan | nan |
| std/l4 | 2e-04 | fp64 | - | - | A = 0.96 | 0.015 |
| std/l4 | 2e-04 | rne | 3.14 | 4/8 | theta = 2.72 | 2.9e+05 |
| std/l4 | 2e-04 | sr | 2.55 | 8/8 | theta = nan | nan |
| std/l4 | 2e-05 | fp64 | - | - | A = 0.993 | 0.081 |
| std/l4 | 2e-05 | rne | 2.55 | 6/8 | theta = 2.15 | 7.3e+02 |
| std/l4 | 2e-05 | sr | 2.55 | 8/8 | theta = nan | nan |
| std/l4 | 2e-06 | fp64 | - | - | A = 0.987 | 0.097 |
| std/l4 | 2e-06 | rne | 2.55 | 5/8 | theta = 2.63 | 4.9e+04 |
| std/l4 | 2e-06 | sr | 2.55 | 8/8 | theta = nan | nan |
