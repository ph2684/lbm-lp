# Why the LBM RNE stall scales as chi ~ sqrt(nu): the ghost dither

Status: partial theory.  The sqrt(nu) is explained (ghost amplitude, an
Ornstein-Uhlenbeck balance); the law that turns the ghost amplitude into the
stall (beta as a function of chi * g) is established by interventions but
**not derived**; the simplest scalar models fail to reproduce it.

Scripts: `scripts/theory_lab.py` (column kernel, bit-identical to `lbmlp.fast`
for BGK, plus TRT / ghost-noise / linear-equilibrium switches),
`theory_ghost.py`, `theory_runs.py` (-> `results/theory_runs.jsonl`),
`theory_fit.py` (-> `results/theory_fit.md|json`), `theory_scalar.py`
(-> `results/theory_scalar.json`).  All local, ~0.5 core-h in total.

## 1. The shear mode and its ghosts

Shear wave u_x(y), one column, sigma form: post = G_eq - (1 - sigma) (G - G_eq),
sigma = 2 - omega = 12 nu / (1 + 6 nu).  Per lattice level c = c_y the
x-momentum moments a_c = sum_{c_iy = c} c_ix G_i (a_0 = G1 - G3,
a_+ = G5 - G6, a_- = G8 - G7) form a D1Q3 problem with three modes:

* J = a_0 + a_+ + a_- (conserved by collision; decays at nu k^2 per step),
* Pi = a_+ - a_- (= Pi_xy, even) and Q = a_+ + a_- - J/3 (odd, sum c_x c_y^2).

Pi and Q have a slaved part (quasi-steady, ~ k J / 6) and a free part, the
ghost, with eigenvalue -(1 - sigma) per step: it flips sign every step and
decays at rate sigma.  In fp64 the free part is gone after ~1/sigma steps.

## 2. Under RNE the ghost is an Ornstein-Uhlenbeck process

Rounding re-excites the ghost every step.  With kicks xi_t of rms s (ulp):

    G_{t+1} = -(1 - sigma) G_t + xi_t   =>   <G^2> = s^2 / (1 - (1 - sigma)^2) = s^2 / (sigma (2 - sigma)).

So D_OU = [sigma (2 - sigma)]^{-1/2} ~ (24 nu)^{-1/2} ulp for s = 1 ulp, nu -> 0.

Measured (`theory_ghost.py`; g = half the rms step-to-step change of Pi, in
ulp of the diagonal populations at the crest): fp16/bf16, N = 16 ... 64,
omega = 1.5 ... 1.99, g follows 1/sqrt(2 sigma) to +-30 % (e.g. bf16 N = 32:
0.56, 1.28, 2.15, 3.64, 4.82, 6.91 against 1.00, 1.58, 2.24, 3.16, 5.00, 7.07).
Over the 123 base rows of `theory_runs.py`, in runs that decay (beta > -0.5):
ln g = 0.64 - 0.47 ln[sigma (2 - sigma)] - 0.04 ln eps - 0.26 ln N,
median g / D_OU = 1.05.  **The exponent -1/2 is the sqrt(nu).**

The ghost is self-generated: with the linear equilibrium (no u^2 terms) g
drops to 0.1 ... 0.5 and beta = -1 exactly (the complete freeze of
`results/mechanism.md`).  Fully stalled runs also have g ~ 0.1 D_OU: a lock
kills its own noise source.  FP32 accumulation of the moments halves g (fp16
N = 32 omega = 1.9: 2.26 -> 1.13); SR in the moment sums raises it (2.86).

## 3. The stall is controlled by chi * g

beta = -1 / (1 + (x / x0)^p) on the 54 base crossover rows (0.3 <= chi <= 3):

| x | x0 | p | rms |
|---|---|---|---|
| chi | 0.48 | 1.55 | 0.267 |
| chi / sqrt(nu) | 4.25 | 3.25 | 0.101 |
| chi g (g = sqrt(gP^2 + gQ^2), measured) | 1.13 | 2.09 | 0.058 |

(chi / sqrt(nu) reproduces X0 = 4.3 of `results/second_var.md` on new runs.)
Threshold: **chi * g ~ 1**, i.e. (relative decrement per step) x (relative
ghost amplitude) ~ 2 eps_u^2.  With g = D_OU = (24 nu)^{-1/2} this is
chi ~ sqrt(24 nu).  With the measured ratio r = g / D_OU, chi* = x0 / g =
(x0 / r) sqrt(24 nu), so X0 = chi* / sqrt(nu) = sqrt(24) x0 / r ~ 4.9 x 1.13 /
1.34 = 4.1 (r = 1.34: median of g / D_OU, g = sqrt(gP^2 + gQ^2), over the 31
partly stalled base rows with -0.8 <= beta <= -0.2; `paper/data/v5_numbers.md`,
from `paper/scripts/v5_figures.py`).  This reproduces X0 = 4.3.  (An earlier
version of this note multiplied by g / D_OU = 0.80 instead of dividing by the
measured ratio; that step was wrong.)  The free exponent of g is 0.85
[0.75, 0.95] (1 not quite inside).

Since g partly *is* an outcome (stalled runs have small g), the collapse on
measured g is partly circular.  The causal tests are interventions at fixed
(N, nu), predicted out of sample from the base fit (`theory_fit.md`):

* **Noise injected into Pi only** (0.25 ... 8 ulp per step, mass and J
  untouched): beta rises monotonically to 0 in all 6 points; rms of the
  prediction 0.095 with chi g against 0.34 for chi / sqrt(nu) (which predicts
  no change).  Bigger ghost = less stall; a "ghost drift competes with the
  hydrodynamic drift" picture (stall ~ sigma g) predicts the opposite and is
  ruled out.
* **TRT** (antisymmetric rate 2 - sigma_m at fixed nu): the stall depends on
  sigma_m, as predicted (smaller sigma_m -> larger Q ghost -> less stall;
  sigma_m = 1 kills it -> worse).  chi g predicts sigma_m <= 0.5 well; it
  fails for sigma_m = 1.5 (non-flipping Q eigenvalue +0.5: beta better than
  predicted; the step-difference estimator of g assumes a flipping ghost).
  Overall rms 0.245 against 0.276.
* **Moment accumulation** (mechanism table, fp16 N = 32 omega = 1.9,
  chi = 0.69): chi g = 1.56 (plain) and 0.78 (fp32 accum) give realised
  fractions 0.66 and 0.32 against the measured 0.70 and 0.33.

Per format the threshold still differs (x0 = 0.95 fp16, 1.31 bf16; ratio 1.37
as for chi / sqrt(nu)): g does not absorb the residual eps_u effect.

## 4. Why FTCS has a sharp step and the LBM a smooth crossover

FTCS has one stored field and no non-hydrodynamic mode: an update below half
an ulp is lost (Croci & Giles, IMA J. Numer. Anal. 43, 1358 (2023)), a step at
chi ~ 0.5.  The LBM carries a flipping ghost whose RNE-fed amplitude
g ~ [sigma (2 - sigma)]^{-1/2} ulp dithers the rounding of the populations;
the dead zone becomes a smooth function of chi g, and since g grows as
nu^{-1/2} for omega -> 2 the threshold moves to chi ~ sqrt(nu).  Without the
self-generated ghost (linear equilibrium) the LBM freezes completely even at
chi = 1.1, worse than FTCS.

## 5. What does not work (negative results)

`theory_scalar.py`: two stored numbers p_{1,2} = s +- G, s' = (1 - delta) s,
G' = -(1 - sigma) G + kick, RNE per number, delta = chi eps_u.

* No kicks: FTCS-like lock (beta = -1 for chi <= 0.5) -- the linear
  equilibrium.
* **Frozen two-point dither** (G' = -G, fixed random amplitude up to 8 ulp):
  no effect at all.  A deterministic period-2 flip is not a dither.
* **External i.i.d. kicks** of kappa/2 ulp: the stall vanishes as soon as
  kappa/2 ~ 0.5 ulp for every chi and sigma (SR-like), beta depends on the
  kick size, not on chi * g, and smaller sigma is *worse* -- the opposite of
  the LBM.

So the LBM law needs the ghost kicks to be rounding errors of the same
populations (feedback: over two steps the previous rounding error is
re-injected with factor -(1 - sigma), so most of the apparent kick is undone,
and only part of it acts as fresh dither).  A model with that feedback and a
deterministic symmetry breaker (the u^2 roundings) was not built; deriving
x0 ~ 1 and p ~ 2 from it is the open step.

## 5b. Decoupling the fast-mode damping from nu (TRT threshold scans)

Hypothesis (the author): the threshold involves both the slow decrement
and the dither lifetime 1/sigma; test by varying a non-equilibrium rate
independently of nu.  In TRT the even rate (Pi ghost) is tied to nu, the odd
rate sigma_m (Q ghost) is free.  Block `decouple`: fixed omega in {1.5, 1.9},
N = 8 ... 128 scans chi, sigma_m in {0.02, 0.1, 0.5, 1}; chi* per group
(`results/theory_fit.md`, `results/theory_decouple.json`):

| prec, omega | chi* at sigma_m = 0.02, 0.1, 0.5, 1 |
|---|---|
| bf16, 1.5 | 0.40, 0.57, 1.17, 1.48 |
| bf16, 1.9 | 0.20, 0.30, 0.59, 0.63 |
| fp16, 1.5 | 0.33, 0.38, 0.60, 0.83 |

* At fixed nu the threshold moves by a factor 2.5 ... 3.7 with the odd-ghost
  damping alone, so **the threshold follows the fast-mode damping, not nu
  itself** -- the hypothesis is confirmed.
* It is not sqrt(sigma_m) of one mode: the local slope d ln chi* / d ln sigma_m
  is ~0.34 and saturates as sigma_m -> 1, where the Pi ghost (rate set by nu)
  still dithers.  The combination that stays constant is chi* g ~ 0.8 ... 1.1
  (measured total ghost amplitude, bf16), i.e. the lifetimes enter through the
  OU amplitudes D ~ (lifetime)^{1/2} of both ghosts.  This is the
  "sqrt(number of dither steps)" form: g^2 = s^2 / (sigma (2 - sigma)).
* fp16 at omega = 1.9 is unusable here (the positive-beta branch removes most
  rows; fits with p < 1 are not thresholds).
* The minimal 2x2 map with an independent fast eigenvalue (section 5) does not
  give this law with external kicks; the decoupling works only in the full
  kernel, where the ghost noise is self-generated.

## 6. Predictions (tested here) and open items

Tested: (i) ghost noise lifts the stall (yes, quantitatively via chi g);
(ii) TRT changes the stall at fixed nu through the antisymmetric ghost (yes;
fails for a non-flipping odd ghost); (iii) accumulation in a wider format
worsens the stall by reducing g (yes, quantitatively).

Untested / open: no DDF shift (the compiled kernel has shifting only; the
unshifted run's rounding at ulp(w_i) should act as a large ghost, consistent
with its non-stall, not checked); the fp16 positive-beta branch at chi ~ 0.1
(beta up to +1.4 here too); the format residual; a derivation of the
chi g law.  Practical reading: anything that enlarges the flipping ghost
(small sigma_m in TRT) reduces the RNE stall, at the cost of ghost noise.
