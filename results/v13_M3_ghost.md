# M3 ghost: non-equilibrium q + j of (SR - fp64 companion), omega_+ >= 1.9 (N = 64 lines not run)

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


rms over replicas and nodes of (q_x + j_x) at 1 decay time, units eps (q_eq = -j in the Lallemand-Luo basis).

| format | block | N | omega_+ | std/bgk | proj/bgk | imx/bgk | irb/bgk | std/l4 | proj/l4 | imx/l4 | irb/l4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | Mc | 8 | 1.98 | 1.06 | 0.595 | 1.57 | 1.34 | 0.322 | 0.328 | 0.286 | 0.277 |
| bf16 | Mc | 12 | 1.95 | 0.684 | 0.408 | 0.974 | 0.916 | 0.207 | 0.203 | 0.168 | 0.181 |
| bf16 | Mc | 17 | 1.9 | 0.517 | 0.267 | 0.639 | 0.647 | 0.145 | 0.141 | 0.119 | 0.12 |
| bf16 | Mn | 32 | 1.9 | 0.56 | 0.279 | 0.619 | 0.648 | 0.138 | 0.14 | 0.117 | 0.119 |
| bf16 | Mn | 32 | 1.95 | 0.818 | 0.393 | 0.935 | 0.942 | 0.183 | 0.199 | 0.162 | 0.169 |
| bf16 | Mn | 32 | 1.98 | 1.44 | 0.622 | 1.61 | 1.48 | 0.259 | 0.286 | 0.224 | 0.227 |
| fp16 | Mc | 11 | 1.95 | 0.708 | 0.416 | 0.916 | 0.916 | 0.205 | 0.215 | 0.172 | 0.172 |
| fp16 | Mc | 15 | 1.9 | 0.5 | 0.305 | 0.621 | 0.635 | 0.15 | 0.143 | 0.123 | 0.127 |
| fp16 | Mc | 21 | 1.98 | 1.09 | 0.637 | 1.45 | 1.47 | 0.313 | 0.309 | 0.25 | 0.253 |
| fp16 | Mc | 34 | 1.95 | 0.726 | 0.413 | 0.935 | 0.912 | 0.201 | 0.198 | 0.155 | 0.161 |
| fp16 | Mc | 49 | 1.9 | 0.514 | 0.298 | 0.652 | 0.654 | 0.145 | 0.137 | 0.117 | 0.118 |
| fp16 | Mn | 32 | 1.9 | 0.507 | 0.282 | 0.61 | 0.644 | 0.15 | 0.143 | 0.119 | 0.126 |
| fp16 | Mn | 32 | 1.95 | 0.705 | 0.411 | 0.892 | 0.944 | 0.192 | 0.205 | 0.158 | 0.164 |
| fp16 | Mn | 32 | 1.98 | 1.15 | 0.651 | 1.5 | 1.49 | 0.295 | 0.33 | 0.255 | 0.246 |

Per collision: range of (q + j)_x at 1 decay time, its growth from 0.25 to 1 decay time, ratio l4/bgk (registered band [0.5, 2]; flag: non-finite value, ratio > 10, or growth > 2x).

| collision | points | (q+j)_x at 1 | growth | l4 / bgk | in [0.5, 2] | non-finite | flag |
|---|---|---|---|---|---|---|---|
| std/bgk | 14 | 0.5-1.44 | 0.415-0.578 | - | - | 0 | - |
| proj/bgk | 14 | 0.267-0.651 | 0.421-0.524 | - | - | 0 | - |
| imx/bgk | 14 | 0.61-1.61 | 0.44-0.493 | - | - | 0 | - |
| irb/bgk | 14 | 0.635-1.49 | 0.409-0.496 | - | - | 0 | - |
| std/l4 | 14 | 0.138-0.322 | 0.453-0.522 | 0.18-0.304 | 0 | 0 | no |
| proj/l4 | 14 | 0.137-0.33 | 0.442-0.514 | 0.46-0.551 | 7 | 0 | no |
| imx/l4 | 14 | 0.117-0.286 | 0.459-0.52 | 0.139-0.198 | 0 | 0 | no |
| irb/l4 | 14 | 0.118-0.277 | 0.454-0.523 | 0.154-0.206 | 0 | 0 | no |
