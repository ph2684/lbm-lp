# The shear-wave stall in binary32: a third significand

Script `scripts/fp32_map.py`; tables in `results/fp32_map.md` and `.json`; runs in `results/fp32_map_runs.jsonl.gz`;
figure `results/fig_fp32_map.{pdf,png}`.  Notation follows the manuscript of PR #27:

* Kn_Delta = 3 nu dt/dx^2 = 1/omega - 1/2;
* sigma-hat = fl(2 - omega);
* RtN for round to nearest.

## 1. Setup

* **Scheme.** The BGK column shear wave as in every 16-bit set: shifted int36 storage, sigma form, full equilibrium,
  RtN.  Every operation is IEEE binary32 (eps_u = 2^-24).
* **Kernel.** A numba float32 kernel compiled without fastmath.  The assembly has no fused multiply-add and the loop
  is vectorized.  It is bit-identical to the emulated fp32 path (`run_col`) at 4 configurations, including
  omega = 1.  The FTCS kernels (variants a and d) are bit-identical too.  Speed is about 5 ns per cell-step, roughly
  100 times faster than the emulator.
* **fp64 reference.** The shear eigenvalue of the linear BGK map.  It matches fp64 runs to 1e-11, since a shear wave
  has no nonlinear term.
* **Amplitude.** The main set uses U = 0.01 · 2^-13 (U/eps_u = 20.5):
  * this is the U/eps_u of fp16 at U = 1e-2;
  * it has the same significand as 0.01, so the quadratic term of f_eq is the same number of ulp as in fp16;
  * the 16-bit u-scan is flat in X0 up to U/eps_u ≈ 20.
  
  U = 1e-2 (U/eps_u = 1.7e5) is the cross-check (Sec. 6).
* **Replicas.** At the main U, 16 replicas scatter in beta by at most 2e-4.  The map therefore uses 2 replicas (1 for
  units over 1.5 h) and the step stencils 1 replica.
* **Design.**
  * chi = 0.7, 1, 1.4 and 2: 19 omegas each, from 0.5 to 1.98, including exactly 1.
  * chi = 0.3 and 0.5: sparse.
  * chi = 0.2: omega 1.6 to 1.98.
  * The sigma-hat = 1/2 neighbourhood on two lines.
  * The step stencils of Sec. 5.
  * U = 1e-2 on chi = 0.7 and 1.4.
  * FTCS at 14 values of chi and three of nu.
  * In all: 112 + 112 + 18 + 56 configurations, about 125 core-h on host B.

## 2. Map and crossings

* **Range.** Every beta = -1/2 crossing lies inside the scanned range (chi 0.2 to 2), so no smaller-chi lines are needed.
* **Over-relaxation branch (omega > 1).**
  * Crossings at omega* = 1.954, 1.901, 1.673, 1.50, 1.495 and 1.32 on chi = 0.2, 0.3, 0.5, 0.7, 1 and 1.4.
  * The chi = 0.7 and chi = 1 lines both cross on the step at sigma-hat = 1/2 (Sec. 5).
* **Below omega = 1.**
  * chi <= 1 is fully frozen (beta = -1.000) from omega = 0.7 or 0.9 up to omega = 1.2.
  * The edge is ragged: on chi = 0.7 and 1, beta recovers at omega = 0.6 and drops again at 0.5.
  * chi >= 1.4 decays, and three configurations there decay faster than fp64 (beta up to +0.08).

## 3. The law chi* ∝ Kn_Delta^q and its prefactor over three formats

Method and design-point sets are those of `tab_v9_fits`: q profiled, A at q = 1/2, and a cluster bootstrap over
design points.

| format | eps_u | points | q (95 %) | A of chi* = A Kn_Delta^1/2 (95 %) |
|---|---|---|---|---|
| binary16 | 2^-11 | 58 | 0.50 (0.40-0.70) | 2.10 (1.85-2.33) |
| bfloat16 | 2^-8 | 36 | 0.55 (0.45-0.65) | 2.84 (2.60-3.05) |
| binary32 | 2^-24 | 76 | 0.55 (0.50-0.65) | 2.13 (1.95-2.29) |

* **The law carries over.** chi* ∝ Kn_Delta^1/2 holds in binary32 with the same exponent.
* **Prefactor.** binary32's prefactor equals binary16's: the ratio is 1.01 (0.89-1.16), over 13 binades of eps_u.
* **What a power of eps_u would need.** It would have to explain both a factor of 1.0 between binary16 and binary32
  and a factor of 1.35 to bfloat16, at an eps_u in between.  The joint fit gives s = +0.018 (+0.007 to +0.028), which is set by bfloat16
  alone.
* **Candidate laws** over all three formats (design points with omega > 1, ln chi* = a + law, AIC):
  * One prefactor per format, with the free exponent, is best.
  * A constant is worse by dAIC ≈ 15.
  * A ~ eps^s and A ~ N^q (a wavelength or mode-Knudsen factor) gain only 1-2 AIC units over the constant.  They
    leave the bfloat16 residual in place.
  * τk* ~ eps_u^1/2 (the kinetic form) is worse still (dAIC ≈ 37).
  * The ghost-amplitude law (chi* ∝ 1/g with ln g = -0.04 ln eps - 0.26 ln N + ...) is excluded (dAIC ≈ 170).  It
    predicts a binary32 threshold 2.3 times higher than binary16's.
* **Both branches together** (omega != 1, also omega < 1; 433 points, [omega(2 - omega)]^1/2 form):
  * the ranking flips: τk* ~ eps_u^1/2 is best, and one X0 per format is worse by dAIC ≈ 29;
  * the reason is the omega < 1 crossings, where (τk*)^2/eps_u = 4.9 to 6.3 in all three formats;
  * so the under-relaxed edge collapses in the kinetic form, and the over-relaxation branch in the Kn_Delta form.
* **Reading.** The prefactor does not depend on eps_u.  bfloat16 carries a format-specific factor of about 1.35 that
  neither eps_u nor N explains.  It may come from the coarsest significand, through the number of ulp the quadratic
  term carries, but that is not tested here.
* **nu form, for cross-checking.** X0 = chi*/sqrt(nu) = 3.68 (binary32), 3.63 (binary16), 4.92 (bfloat16).
* **Older form.** The [omega(2 - omega)]^1/2 form of PR #27 Sec. 3 gives X0 = 1.07 (binary32), against 1.00 and 1.19 in the same joint fit (1.03 and 1.19 in PR #27).

## 4. omega = 1

* **In binary32 omega = 1 is not an isolated lock.** On chi <= 1 it lies inside a frozen band from omega ≈ 0.7 to 1.2.
* **chi = 1.4.** omega = 1 is a shallow local dip: beta is -0.395 there, against -0.24 at 0.98 and -0.36 at 1.02.  The
  deepest point of that line is at omega ≈ 1.2 (-0.78).
* **chi = 2.** No dip at all.
* **The 16-bit picture does not carry over here.** There the stall is pinned to omega = 1 (fp16 chi 1.4 stalls at
  1.00-1.03), with no comparable band above it.

## 5. Steps at sigma-hat = k/4

* **Design.** The registered rule of `notes/kinetic-prereg.md`, read off in binary32.
  * Positions: teeth at omega = 0.75, 1.25, 1.5 and 1.75; matched odd-k/16 controls at sigma = 19/16, 13/16, 11/16
    and 9/16.
  * Lines: chi = 0.5 and 1.
  * Stencil: sigma0, ±1e-3, ±2e-3 and ±5e-3.  The fp32 plateau of sigma-hat is about 1e-7 wide, so the stencil is
    centred on a point.
* **Result.**
  * All 6 unsaturated teeth step upward as omega increases.  The jump across ±1e-3 is +0.09 to +0.48, largest at
    sigma-hat = 1/2 on chi = 1.
  * None of the 4 unsaturated controls steps (|jump| <= 0.02).
  * Fisher p = 0.005, so the rule's verdict is **confirmed** in binary32.
* **Shape.** The steps are flat on either side within ±5e-3.  The value exactly at sigma0 lies between the two sides.

## 6. U = 1e-2 against matched U/eps_u

* **Fraction of frozen replicas** (beta <= -0.9).
  * Nearly always 0 or 1 per configuration.
  * Only chi = 1, omega = 1.9 is bimodal: 2 of 8 replicas freeze, and 6 sit at -0.03.
* **Below omega ≈ 1.2.** Both amplitudes freeze alike (chi = 0.7: all replicas frozen from omega = 0.8 to 1.05).
* **Over-relaxation branch.** At U = 1e-2 the branch stalls much less on chi = 0.7:
  * beta at omega 1.5 / 1.8 / 1.95 is -0.13, -0.08, -0.02 against -0.50, -0.23, -0.08 at the main U;
  * the crossing moves from omega 1.50 to 1.37.
* **At larger chi the change goes the other way.** chi = 2, omega = 1.5 goes from -0.005 to -0.127.
* **Comparison with 16 bit.** The 16-bit u-scan also shows X0 falling and beta > 0 appearing above U/eps_u ≈ 20.
  binary32 at U = 1e-2 is four decades further out.
* **Scope of a binary32 statement.** It covers the matched case U/eps_u ≈ 20.  At the amplitude of a practical binary32
  run (U ~ 1e-2), the frozen band below omega ≈ 1.2 is the same, but the over-relaxation threshold is lower and
  depends on U.

## 7. FTCS control

* **Result.** Explicit FTCS for the heat equation in binary32 (variant d, also a at nu = 0.03): beta jumps from -1.00
  to about +0.2.
  * At nu = 1e-3 and 0.03 the jump is at chi* = 0.77.
  * At nu = 0.25 it is at chi* ≈ 0.62, with alternating signs above it.
* **Comparison with 16 bit.** The 16-bit values are 0.87 to 0.56, falling with nu.
* **Reading.** The finite-difference threshold is the same in chi in all three formats.

## 8. What it means for a real binary32 simulation

* **Size of the stalled modes.** A mode of wavelength N cells stalls when chi = nu k^2/eps_u falls below chi*.  At the
  crossings, N* = 3600 to 7200 cells on the over-relaxation branch, and 12 000 to 20 000 below omega = 1.
* **Run length.** One e-fold of decay takes 1/(chi eps_u) = 1.7e7 to 8e7 steps.
* **Who is affected.** A binary32 LBM run with wavelengths of a few thousand cells and 1e7 to 1e8 steps is inside the
  stalled region.  This holds above all for 0.7 <= omega <= 1.2 (Kn_Delta between 0.33 and 0.93).  There the band
  freezes chi up to 1, i.e. N up to 2 pi (nu/eps_u)^1/2: about 8000 cells at omega = 1.
* **Who is not.** Ordinary runs (N of a few hundred, 1e5 to 1e6 steps) are far from it.

## Consequences for the manuscript

* **The binary32 \TBD can be closed in favour of the law.**
  * chi* ∝ sqrt(Kn_Delta) recurs with a third significand.
  * The exponent is the same: q = 0.55 (0.50-0.65) in binary32.
  * The prefactor A = 2.13 (1.95-2.29) equals binary16's 2.10.  So between binary16 and binary32 it does not depend on eps_u, and
    bfloat16's 2.84 is a format-specific factor, not a trend in eps_u.
  * The steps at sigma-hat = k/4 recur, confirmed under the registered rule.
* **omega = 1 needs rewording.** In binary32 it is the edge of a frozen band 0.7 <= omega <= 1.2, not an isolated
  lock.
* **Proposed text for the \TBD.** "In binary32 (eps_u = 2^-24), at the same U/eps_u, the threshold follows
  chi* = A Kn_Delta^q with q = 0.55 and A = 2.13, the binary16 value within its interval.  The prefactor is therefore
  independent of eps_u over 13 binades, and the larger bfloat16 value is a property of that format.  The steps at
  sigma-hat = k/4 recur, while the stall at omega = 1 widens into a band 0.7 <= omega <= 1.2."
* **Fallback wording**, if the 16-bit picture is read as not carrying over.  "A binary32 map at matched U/eps_u
  reproduces the over-relaxation threshold of binary16 but not the isolated stall at omega = 1, which becomes a band.
  At U = 1e-2 the over-relaxation threshold moves with the amplitude.  The omega = 1 claims are therefore stated for
  16-bit formats."
* **Practice paragraph.** "Avoid omega = 1" becomes "avoid 0.7 <= omega <= 1.2 for long waves" in binary32.  A
  binary32 statement should name its U/eps_u.
