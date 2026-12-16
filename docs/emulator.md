# The emulator and the early sweeps

> The top README of the development repository at the source commit, kept for its description of the emulator. Links are relative to `docs/`.

LBM in low precision (FP16/BF16 arithmetic) on CPU emulation.

A D2Q9 BGK solver in which **every** arithmetic operation is rounded to the
target format (fp64 / fp32 / fp16 / bf16), not only the storage.  The goal is
to separate the error that remains once the known fixes (DDF shifting) are in
place, and to show that the part coming from rounded *coefficients* follows
closed-form predictions.

```powershell
uv sync
uv run pytest
uv run python scripts/sweep.py --jobs 16   # writes results/sweep.{md,json}
uv run python scripts/poiseuille.py --jobs 12   # results/poiseuille.{md,json}
uv run python scripts/storage.py --jobs 12      # results/storage.{md,json} (needs sweep.json)
uv run python scripts/dense.py --jobs 12        # results/dense.{md,json}
uv run python scripts/hardware.py --jobs 12     # results/hardware.{md,json}
uv run python scripts/residual.py --jobs 12     # results/residual.{md,json}
uv run python scripts/ceiling.py --jobs 12      # results/ceiling.{md,json}: Re ceiling, H <= 256
uv run python scripts/tolerance.py              # results/tolerance.{md,json} from ceiling.json
uv run python scripts/causal.py                 # results/causal.{md,json}: chi vs Re vs Ma_D
uv run python scripts/collapse.py               # results/collapse.{md,json}: decaying vs forced on chi
uv run python scripts/stagnation.py --jobs 12   # results/stagnation.{md,json}: RNE stagnation, state rounding vs N
uv run python scripts/mechanism.py --jobs 4     # results/mechanism.{md,json}
uv run python scripts/replicas.py --jobs 12     # results/replicas.{md,json}: independent RNE replicas
uv run python scripts/sr_equiv.py --jobs 4      # results/sr_equiv.{md,json}: SR, numpy vs compiled
uv run python scripts/stats.py                  # results/stats.md from all of the above
```

The sweeps take hours of CPU; run them on a server, not a laptop.

## Rounding semantics

`lbmlp.precision.Arith` performs `+ - * /` on target-format operands.

* **RNE (default).** The operation is evaluated in a wider IEEE format and
  rounded once to the target, round-to-nearest-even.  fp16 and bf16 compute
  in fp32 (24 bits), fp32 computes in fp64 (53 bits).  Because the wide
  format has at least `2p + 2` significand bits (`p` = 11, 8, 24), the double
  rounding is innocuous and the result equals the correctly rounded IEEE
  operation in the target format.  Tested against exact rational arithmetic.
* **SR** (`rounding="sr"`). The operation is evaluated in fp64 and rounded to
  one of the two neighbouring target values, up with probability equal to the
  fractional distance.  For fp16 operands `+ - *` are exact in fp64 before
  rounding.
* **RZ** (`rounding="rz"`). Round toward zero (truncation) of the exact
  result: evaluated in fp64, with the TwoSum error correcting the rare inexact
  fp64 sum (bf16 operands far apart in exponent).  Also accepted by
  `store_rounding`.  See `notes/rz-feasibility.md`.
* No fused multiply-add is formed anywhere.
* Moment sums are explicit sequential adds over directions 0..8 (never numpy
  reductions, whose order and accumulator width are unspecified).  Products
  with lattice velocities `c in {-1, 0, 1}` are exact, so `c.u` costs at most
  one rounded add.
* Constants are rounded once from their exact value with `round_scalar`
  (casting a Python float to `ml_dtypes.bfloat16` goes through fp32 and can
  double-round).  Diagnostics are evaluated in fp64 from the stored state.

## Compiled kernel (`lbmlp.fast`)

The numpy solver (`lbmlp.d2q9.D2Q9`) is the reference.  `lbmlp.fast.Fast`
wraps a constructed solver and advances it with a numba kernel that performs
the same operations in the same order; it is a verified accelerator (about
20x faster), used by the v3 scripts (`ceiling`, `stagnation`, `mechanism`,
`replicas`).

* Every operation is evaluated in fp64 and rounded once to the target by
  integer manipulation of the fp64 bits (correctly rounded, since fp64 has at
  least `2p + 2` bits).  With **RNE the kernel is bit-identical** to the numpy
  solver, including overflow to inf / nan (`tests/test_fast.py`: all formats,
  omega and sigma form, rounded and int36 weights, fp32 accumulation, 16-bit
  storage, shear wave, Poiseuille, Kolmogorov).  RZ is bit-identical too
  (shear wave, Kolmogorov).
* No fastmath, FP contraction (FMA), reassociation or flush-to-zero: the
  tests check the decorator options, the LLVM IR and the machine code, and
  that a multiply-add whose fused and unfused results differ (fp64 and fp16)
  gives the unfused one.  `error_model="numpy"` only gives IEEE `x / 0`.
* **SR draws a different random stream** (splitmix64, 64 bits per rounding)
  and is equivalent in distribution only: per value, P(round up) equals the
  fractional distance and the numpy frequency (tests); per flow,
  `results/sr_equiv.md` compares 64 replicas of each kernel in 23
  configurations (pooled chi^2 = 18.5 for 23 dof, max |z| = 2.4, smallest
  two-sample KS p = 0.08).

`lbmlp.steady.newton_steady` gives the exact fp64 steady state of the lattice
map (residual ~1e-16) for x-invariant forced flows; `lbmlp.forced` runs
Poiseuille and Kolmogorov flow from rest or from that state.

## Switches (`lbmlp.d2q9.Config`)

| switch | values | meaning |
|---|---|---|
| `precision` | fp64, fp32, fp16, bf16 | format of every stored value and every op |
| `shift` | on / off | DDF shifting: store `f_i - w_i`, sum `rho - 1` directly |
| `relax` | omega / sigma | `f - omega~ (f - feq)` or `feq + (sigma~ n - n)`, `sigma = 2 - omega = 12 nu / (6 nu + 1)` from fp64, rounded once |
| `weights` | rounded / int36 | `w_i` rounded to the format, or populations stored x36 so weights are 16, 4, 1 (exact); `1/36` is applied by a correctly rounded division |
| `scale_exp` | int | populations stored x `2**s` (exact range shift) |
| `rounding` | rne / sr | round to nearest even, or stochastic rounding |
| `coef_precision` | None, fp32, fp16, bf16 | round the coefficients to this format instead (diagnostic: e.g. fp64 arithmetic with fp32 coefficients) |
| `force_prefactor` | None, omega, sigma | Guo forcing prefactor formed as `1 - omega~/2` or `sigma~/2` (default: the form of `relax`) |
| `storage` | None, fp16, bf16 | round the populations to this format after every step (16-bit storage with wider arithmetic) |
| `store_rounding` | None, rne, sr | rounding at the store (default: `rounding`) |
| `accum` | None, fp32 | sum the moments in this wider format, then round once |
| `sr_bits` | None, int | SR with this many random bits (hardware-like, biased by up to `2**-k` ulp) |

`D2Q9(..., force=F, walls=True)` adds a Guo body force along x and half-way
bounce-back walls in y (pure copies).

## Predictions (`lbmlp.predict`)

Coefficients that multiply the state every step change the decay rate
`lambda` of a shear mode.  For a relaxation-rate error alone the relative
bias is `dnu/nu`:

* omega rounded: `dnu/nu = -2 domega / (omega sigma)` (amplified by `1/sigma`);
* sigma rounded: `dnu/nu = 2 dsigma / (sigma (2 - sigma))`, bounded by about
  the unit roundoff.

Rounded weights add three moment errors, `e_mass = sum w~ - 1`,
`e_cs2 = 3 sum c_x^2 w~ - 1`, `e_visc = 9 sum c_x^2 c_y^2 w~ - 1`.  With
shifting, momentum leaks by `-omega e_cs2` per step; without shifting mass
and momentum are rescaled together and only `omega (e_mass - e_cs2)` counts:

`dlambda/lambda = (1 + e_visc) nu(omega~)/nu - 1 + leak / (nu |k|^2)`.

`predicted_bias` evaluates the exact linear (Fourier-mode) amplification
factor with the rounded coefficients, which also contains lattice `O(k^2)`
terms; `closed_form_bias` is the leading-order formula above.

## Records of the paper

The paper (`paper/main.tex` (not in this public snapshot)) takes every number from generated macros. Verdicts of the v21b runs, by criterion:
[results/v21.md](../results/v21.md) and [results/v21b_s1.md](../results/v21b_s1.md),
[v21b_s2.md](../results/v21b_s2.md), [v21b_s3.md](../results/v21b_s3.md); run conditions:
[results/v21_conditions.md](../results/v21_conditions.md); registrations and their verdicts by version:
[notes/registrations.md](../notes/registrations.md); every macro with its value and generator block:
[paper/data/v21_numbers.json](../paper/data/v21_numbers.json) (`paper/scripts/v21_numbers.py`, which also writes
[results/v21_text_verdicts.md](../results/v21_text_verdicts.md)); numbers that left the text, with the sentence they
stood in: [results/v21_text_left.md](../results/v21_text_left.md) (`paper/scripts/v21_text_left.py`).
The manuscript, its figures, Table I, the number files and the build are described in [paper/README.md](../paper/README.md).
The results sections below record the early sweeps of the emulator (`scripts/*.py`), not the results of the paper.

## Results

Full table: [results/sweep.md](../results/sweep.md) (decay-rate bias vs fp64,
mean +- standard error over phase-shifted replicas).  In short, at U = 0.01:

* **Rounded weights** leak momentum (with shifting) exactly as predicted:
  fp16 +1.36 (pred. +1.36) for the shear wave, +0.68 (+0.68) for TGV; in bf16
  the momentum grows and the run blows up (pred. -11).  Integer-scaled
  populations (int36) remove it.
* **Relaxation rate** with shifting, int36 and stochastic rounding: omega
  rounding gives fp16 -4.2e-3 +- 0.7e-3 (pred. -4.1e-3), fp16 omega = 1.99
  -2.2e-2 (-2.4e-2), bf16 omega = 1.99 -0.20 (-0.22); sigma rounding stays
  at the noise floor (pred. 2e-4 to 1e-3).
* **Round-to-nearest state rounding** is a separate, larger effect: when the
  per-step relative change of the mode (lambda = 3.4e-4) is below the unit
  roundoff (fp16 4.9e-4, bf16 3.9e-3), RNE stagnates the decay (fp16 -0.15,
  bf16 -0.8 for the N = 32 shear wave), independent of the coefficients.
  Stochastic rounding removes it.

Follow-up diagnostics: [results/followup.md](../results/followup.md)
(`scripts/followup.py`).

* **fp32** (no stagnation, but RNE still leaves a trace): RNE puts rounded
  weights 25-33 % above the prediction and leaves int36 residuals of
  1e-6 to 1e-5; with SR both match the prediction within 1e-7 (rounded
  weights -4.14e-5 vs -4.13e-5, int36 +2.8e-7 vs +2.5e-7).  fp64 arithmetic
  with fp32 coefficients (`coef_precision="fp32"`) reproduces the
  prediction, so the formula has no missing term.
* **bf16 SR at omega = 1.99** decays faster than predicted by +0.045 +- 0.008
  (128 replicas; omega relaxation is off by the same amount).  It disappears
  when the u^2 terms of the equilibrium are dropped and grows with U
  (U = 0.005, 0.01, 0.02: +0.006, +0.043, +0.093): rounding noise
  coupled through the nonlinear equilibrium raises the effective viscosity.
  It is not a coefficient effect, and is below the fp16 noise floor.
* **RNE near omega = 2** does not stagnate even at u/lambda = 3.7 (fp16, N = 16:
  -0.02 +- 0.05, 64 replicas): the non-equilibrium part decays only by
  |1 - omega| = 0.99 per step, so the rounding keeps the populations moving
  by ~36 ulp per step (8 ulp at omega = 1.9) and they do not lock.  Instead
  the replicas scatter (s.d. 0.4), and at u/lambda = 15 (N = 32) the decay is
  off by +2 +- 0.5.  lambda < u is necessary for stagnation, not sufficient.

### Force-driven Poiseuille flow

[results/poiseuille.md](../results/poiseuille.md) (`scripts/poiseuille.py`):
D2Q9 BGK with Guo forcing, half-way bounce-back walls, from rest over 12
diffusion times.  The Guo prefactor is written as `1 - omega/2` or `sigma/2`
and rounded like the other coefficients.  fp64 matches the exact discrete BGK
profile (including the slip `F (16 Lambda - 3) / (24 nu)`) to 2.4e-5.

* **RNE** loses the flux whenever the per-step momentum input is small against
  the unit roundoff, `chi = F / (U u) = 8 nu / (H^2 u)`.  Below chi = 1 the
  flow stalls at u / u_ref ~ (1-2) chi; above it the error is ~(0.2-1) / chi,
  in fp32 too (+8.8e-4 at chi = 440).  The force magnitude itself does not
  matter (U scan and `scale_exp`).  Refinement lowers chi as 1/H^2 at fixed
  nu, so the error grows with resolution: fp16 omega = 1.9 gives +6 %, -56 %,
  -87 % at H = 8, 16, 32; bf16 omega = 1.5 gives -41 %, -82 %, -95 %.
* **SR** removes it: all SR rows agree with the coefficient prediction
  (chi^2 52/53), e.g. fp16 H = 32 omega = 1.9 +3.6e-2 +- 0.5e-2 vs +3.75e-2
  (an omega-form viscosity error).  bf16 diverges at H = 32 omega = 1.99.
* The **prefactor form** changes the force error only at O(u) in both forms;
  the omega form's u/sigma error enters through the viscosity, as in the
  shear wave.  The wall slip follows the centreline velocity.

### 16-bit storage with fp32 arithmetic

[results/storage.md](../results/storage.md) (`scripts/storage.py`): with DDF
shifting, fp16 storage alone gives |bias| <= 1e-3 (RNE) and <= 1.4e-4 (SR at
the store) where fully 16-bit arithmetic gives up to +1.36; bf16 RNE storage
gives ~2 % (+2.1e-2 +- 0.5e-2 at omega = 1.99), bf16 SR storage <= 5e-4.
Without shifting, storage alone fails even with fp32 arithmetic (-0.40 to -1).

### Coefficient and state parts separately

[results/dense.md](../results/dense.md) (`scripts/dense.py`): omega from 1.5 to
1.995, N = 16-64, U = 0.005-0.02, each split into the coefficient part (fp64
arithmetic, 16-bit coefficients), the state part (fp64 arithmetic, 16-bit
storage) and the full 16-bit run.

* The coefficient part equals the prediction to 1e-14.
* The state part is the same in omega and sigma form.  fp16 RNE stays within
  5e-3 everywhere (no u/sigma floor, which would reach 0.1 at omega = 1.995);
  bf16 RNE grows as sigma -> 0 (~0.2 u/sigma at omega >= 1.98) and with N, not
  with U.  SR at the store removes most of it.
* Full SR = coefficient + state in the omega form; the sigma form leaves a
  positive residual at small sigma (see below).  Full RNE is far larger than
  either part: the 16-bit operations, not the coefficients or the storage,
  dominate RNE.

### Small-sigma SR residual

[results/residual.md](../results/residual.md) (`scripts/residual.py`): the
sigma-form full-SR residual (fp16 omega = 1.995: +2.3e-2 +- 0.7e-2 at
U = 0.01) is not a fitting artefact: per-replica log fits, log and
least-squares fits of the replica-mean amplitude and three fit windows agree.
It grows with U (fp16 omega = 1.995: +0.003, +0.023, +0.048; bf16
omega = 1.99: +0.10, +0.20, +0.39 at U = 0.005, 0.01, 0.02) and is
consistent with zero once the u^2 terms of the equilibrium are dropped: the
same nonlinear SR-noise viscosity as above, not a coefficient effect.  It is
much weaker in the omega form.  bf16 at omega = 1.95 keeps ~+0.02 with the
linear equilibrium (2.8 sigma, open).

### Hardware-like rounding

[results/hardware.md](../results/hardware.md) (`scripts/hardware.py`): 8 random
bits per stochastic rounding give no detectable bias; fp32 accumulation of the
moments is harmless with SR and reduces the bf16 omega = 1.99 offset from
+4.4e-2 to +1.6e-2, but with RNE it makes the stall worse (fp16 -0.83 vs
-0.17 at N = 32, omega = 1.9).

### chi law of the RNE flux error (v3)

`chi` = per-step relative momentum input / eps_u (Poiseuille 8 nu / (H^2
eps_u), Kolmogorov nu k^2 / eps_u, decaying modes lambda / eps_u).
`ceiling.py` writes per-job lines to `results/ceiling*.jsonl` (not tracked;
`--plan N` / `--keys` split the jobs into batches, a plain run merges them).

* [results/ceiling.md](../results/ceiling.md): Poiseuille (H = 8-256) and
  Kolmogorov (L = 16-256), omega = 1.5, 1.9, 1.99, from rest and from the
  exact fp64 steady state, 20 diffusion times.  RNE gives err = -1 (stall) for
  chi << 1 and |err| = c / chi for chi >= 1 in fp32, fp16 and bf16 alike;
  c medians from rest 0.46 (Kolmogorov) and 0.45 (Poiseuille).  Below chi = 1
  the start matters (from exact: bf16 +0.3, runaways, NaN at omega = 1.99).
  Channel width nx = 4, 16 changes nothing from rest.
* [results/causal.md](../results/causal.md): fixed chi with U (Re, Ma_D) varied,
  fixed Re with chi varied.  From rest log |err| = -0.98 log chi
  + 0.01 log Re (+- 0.07); Ma_D adds nothing (-0.05 +- 0.08).  The scatter at
  fixed chi (+- 0.15 near chi ~ 1) is not monotonic in U.
* [results/tolerance.md](../results/tolerance.md): c90 = 1.1 (fp32), 0.6 (fp16,
  bf16); |err| <= eta needs chi >= c90 / eta.
* [results/collapse.md](../results/collapse.md): decaying and forced flows share
  the form but not c (median 0.02 vs 0.33).
* [results/stagnation.md](../results/stagnation.md),
  [results/mechanism.md](../results/mechanism.md): the RNE stall is not an exact
  fixed point; the per-step decrement (0.3-2 ulp per node) is rounded away, and
  dither (SR, SR moments) restores it.
* [results/replicas.md](../results/replicas.md): with independent sub-ulp dithered
  RNE replicas the RNE chi^2 against the coefficient prediction is far above
  its dof; RNE errors are state errors, not coefficient errors.

### Statistics

[results/stats.md](../results/stats.md) (`scripts/stats.py`): z-scores against the
prediction and chi^2 over SR rows (RNE phase replicas are deterministic shifts
of one flow, not iid).  Poiseuille and the omega = 1.9 tables are consistent;
the TGV excess comes from a no-shift row and a second-order miss of the
rounded-weight prediction (0.2 % of +0.68); the omega >= 1.95 shear tables
carry the small-sigma SR residual.
