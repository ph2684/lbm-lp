# SR kick variance along Lambda = 1/4 (TRT, omega_- = 2 - omega_+) and BGK, chi = 0.3 at omega_+

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


kappa in units eps^2 / N, sampled from 512 single SR steps of stored states at 0.2, 0.6, 1 decay times (mean of the three).

| format | omega_+ | N | omega_- (TRT) | kappa TRT | kappa BGK | BGK / TRT |
|---|---|---|---|---|---|---|
| fp16 | 1.5 | 122 | 0.50 | 0.85 | 6.9 | 8.12 |
| fp16 | 1.9 | 49 | 0.10 | 0.157 | 10.2 | 65.4 |
| fp16 | 1.95 | 34 | 0.05 | 0.144 | 10 | 69.7 |
| fp16 | 1.98 | 21 | 0.02 | 0.14 | 11.3 | 80.5 |
| bf16 | 1.5 | 43 | 0.50 | 0.845 | 6.95 | 8.22 |
| bf16 | 1.9 | 17 | 0.10 | 0.165 | 9.77 | 59.2 |
| bf16 | 1.95 | 12 | 0.05 | 0.13 | 11.6 | 89.5 |
| bf16 | 1.98 | 8 | 0.02 | 0.151 | 10.1 | 67.1 |
