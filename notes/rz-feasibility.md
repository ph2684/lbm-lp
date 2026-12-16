# RZ (round toward zero) as a third rounding mode: feasibility

Status: implemented and smoke-tested; no full scan yet.

## 1. Support and cost

RZ was not in the emulator (only RNE and SR).  It is now `rounding="rz"`
(and `store_rounding="rz"`), for every arithmetic operation and the store, in
both the numpy reference (`lbmlp.precision.Arith`, shifted and unshifted) and
the compiled kernel (`lbmlp.fast`, shifted only, as before).  Initial data and
constants stay RNE, as for SR.

* Correctness: the result is the truncation of the exact result.  `*` is
  exact in fp64; an fp64 quotient of p-bit operands never lands on a target
  value unless the exact one does (relative gap >= 2**-2p >> 2**-53); an fp64
  sum can be inexact only for bf16 operands > ~45 binades apart, and is then
  corrected with its TwoSum error.  Tested against exact rationals
  (`tests/test_precision.py`, including such gaps) and kernel = numpy bit for
  bit (`tests/test_fast.py`, 7 configurations x 2 flows).
* Diff: +43 / -3 lines in `precision.py`, +58 / -39 in `fast.py` (the mode flag becomes
  0/1/2; add/sub sites call `_radd`, which only adds work for RZ).
* RNE and SR are unchanged: numpy paths untouched; the kernel gives
  bit-identical states and unchanged-counts against the `origin/main` kernel in
  54 cases (fp16/bf16/fp32 x RNE/SR x plain/fp32-accum/omega form x
  shear/TGV/Kolmogorov, 3000 steps; SR draws the same random stream).  Full
  test suite: 141 passed.

## 2. Smoke test (`scripts/rz_smoke.py` -> `results/rz_smoke.{md,json}`)

Decaying shear wave (the decaying Kolmogorov mode) N = 16, 32, 64 and TGV
N = 16, 32; omega = 1.5, 1.9; fp16, bf16; shift on/off; RNE / SR / RZ; 4
replicas; 4 e-folds.  120 runs, 0.38 core-h on host A.  RZ amplitudes reach
exactly 0 before the end, so the error is read from the first 1/e time:
beta_e = t_e(fp64) / t_e - 1.

| | RNE | SR | RZ |
|---|---|---|---|
| shifted, beta_e chi | -0.03 (fp16), -0.11 (bf16); stalls at small chi | ~0 | **+10.0 ... +10.4 (omega 1.5), +12.7 ... +13.6 (omega 1.9)** |
| shifted, abs. mass drift per step / eps_u | <= 2e-3 | <= 2e-5 | <= 1e-4 |
| unshifted, mass drift per step / eps_u | abs. <= 0.14 | abs. <= 0.02 | **drain 8.5 ... 11** |

* **Shifted: over-decay, never a stall.**  The extra decay per step is a
  constant c eps_u with c ~ 10 (omega = 1.5) or ~ 13 (omega = 1.9), the same
  for fp16 and bf16, shear wave and TGV, N = 16 ... 64; hence
  beta = +c / chi down to chi = 0.02, where RNE is fully stalled.  A
  floating-point relative bias toward zero of ~0.7 eps_u per rounding acts on
  the deviations of both signs, i.e. a magnitude damping proportional to the
  state, not a dead zone.  No sqrt(nu) shift: c changes by 1.3 between
  omega = 1.5 and 1.9 while sqrt(nu) changes by 3.1.
* **Unshifted: mass drain**, as predicted for positive populations: about
  9 eps_u per step (e-fold of the mass in ~230 steps in fp16, ~30 in bf16),
  after which the runs die.  The shifted RZ mass stays put (the deviations
  have both signs).
* RNE and SR rows reproduce the known picture (RNE stall below chi ~ 1,
  SR unbiased).

## 3. Is a full scan worth it?

For the paper RZ is a clean third point: the sign of the error follows the
bias of the rounding (RNE: stall at chi ~ sqrt(nu); SR: none; RZ: over-decay
+c/chi, scale-free).  A scan of the stagnation-S style, shifted only
(shear N = 16 ... 128 x omega = 1.5 ... 1.99, 16 replicas; TGV N = 16 ... 64,
4 replicas; fp16, bf16): 70 runs, ~5 core-h (about 20 min on host A at 18
workers); ~15 core-h with matched RNE/SR.

Open: c(omega) from a per-operation count (mean-field bias along the update
chain); the U dependence (scale-free predicted until subnormals; only
U = 0.01 run); forced flows (Poiseuille / Kolmogorov steady state under RZ).

Done: `notes/rz-scan.md` (full scan, c(omega) accounting, U scan).
