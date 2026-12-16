# v9: pinning q of the shear-wave threshold, and filling the FTCS gap

Base: main 4f2bcdd.  Scripts `scripts/q_pin.py`, `scripts/ftcs_gap.py`; results `results/q_pin*.{md,json}`,
`results/ftcs_gap.{md,json}`.  Runs on host A (tsp jobs 77, 79, 80); raw series in
`<data-root>/v9pin/raw/` (not committed).

## 1. q of the shear wave

### Design (before any run)

`q_pin.py --design` (-> `results/q_pin_design.md`) fits the 36 design points of Table I with q fixed at 0, 1/2
and 1 and predicts beta on candidates at chi in {0.5, 0.7, 1, 1.4, 2, 3}, N on the half-octave grid, nu up to
1/2 (omega >= 0.5; the 36 stop at omega = 1, nu <= 0.15).

* q = 1/2 and q = 1 differ most at large chi and large nu: fp16 chi = 2, N = 128 (nu 0.41): -0.58 against
  -0.93; chi = 3, N = 96: -0.27 against -0.75.  bf16 chi = 2-3, nu = 0.1-0.45: up to 0.7 apart.
* q = 0 differs from the others at small chi and small nu (fp16 chi = 0.5, nu < 0.006: -0.44 against ~0).
* So the design spreads nu over the whole feasible range at every chi: 43 fp16 and 34 bf16 new configurations
  (21 + 23 with a spread of the three predictions >= 0.3).  Same protocol, replicas, seeds and window as
  block N of `second_var_runs.py` (kernel `lineq_crossover.work`, full equilibrium).  The 19 configurations
  already among the 36 were rerun and agree to 2e-15 in beta.

### What the runs showed

* For omega >= 1 the 36 and the new points obey one law with q = 1/2.  Design-point bootstrap (1000 resamples,
  `v8_numbers` estimator), 95 %:

  | set | fp16 q | fp16 X0 = chi*/sqrt(nu) | bf16 q | bf16 X0 |
  |---|---|---|---|---|
  | old 36 (Table I, reproduced) | 0.45 (0.20-1.30) | 3.53 (2.50-4.67) | 0.65 (0.35-1.70) | 5.15 (4.32-5.72) |
  | old + new, omega >= 1 (58 / 36 points) | 0.50 (0.40-0.70) | 3.63 (3.20-4.04) | 0.55 (0.45-0.65) | 4.92 (4.51-5.28) |
  | new only, omega >= 1 (34 / 24) | 0.55 (0.45-0.65) | 3.66 (3.38-3.95) | 0.50 (0.40-0.65) | 4.79 (4.25-5.27) |
  | old + new, all omega (67 / 46) | 0.30 (0.20-0.45) | 2.92 (1.97-3.57) | 0.30 (0.15-0.45) | 3.86 (2.71-4.78) |

  With omega >= 1, q = 1 and q = 0 are excluded in both formats (no resample at q >= 1 or q <= 0; 1 of 1000 at
  q >= 1 for bf16 new-only).  rms at the best q 0.077 (fp16) and 0.098 (bf16), as good as the 36 alone; at
  q = 1 it is 0.115 / 0.175, at q = 0 0.24 / 0.28.  Out of sample, the q = 1/2 fit of the 36 predicts the 34
  fp16 new points with rms 0.055 (q = 1: 0.096, q = 0: 0.278) and the 24 bf16 points with 0.096 (0.205,
  0.283).
* Below omega = 1 the law fails.  At fixed chi >= 1, beta is not monotone in nu: it reaches -1 near omega = 1
  and returns towards 0 (and above) as omega falls to 0.5 (set R, N steps of 8 / 4 over 0.5 <= omega <= 1.3,
  added after the Q runs showed this):
  * fp16 chi = 1: -1.00 at omega 0.97-1.11, -0.46 at 0.84, -0.14 at 0.69, +0.11 at 0.54.
  * fp16 chi = 1.4: -0.59 at 1.02, -0.15 at 0.94, ~0 for omega <= 0.87.  chi = 2: never below -0.16.
  * fp16 chi = 0.7: -1.00 for 0.65 <= omega <= 1.21, then -0.46 ... -0.09 for omega 0.62 ... 0.53.
  * bf16 the same: chi = 1 stalls for 0.84 <= omega <= 1.13 and recovers to -0.04 at 0.58; chi = 1.4 stalls at
    1.08-1.21 and is ~0 for omega <= 0.77; chi = 0.7 recovers partly below omega 0.68.
  So at omega ~ 0.55-0.6 (nu ~ 0.4) the threshold is chi* ~ 0.6-0.8 in both formats, i.e. it moves back to the
  FTCS step (0.56-0.60 at nu ~ 0.25, Sec. 2), and the monotone chi/nu^q crossover cannot fit the full nu
  range (rms 0.18 / 0.25, q pulled to 0.3).  omega = 1 is where the non-equilibrium factor 1 - omega changes
  sign (f = f_eq after collision), so a change of regime there is plausible; no mechanism was tested.
* No replica was lost in Q or R; some stalled rows have frozen replicas (amplitude unchanged over the last
  sample), all with beta <= -0.95.

## 2. FTCS gap

Block G of `ftcs_gap.py`: chi = 0.32, 0.34, ..., 0.90 (20 values) at every N = 8 ... 1024 of block E with
1e-4 <= nu <= 0.45, fp16 and bf16, variants d (Croci-Giles first-difference form, as in the manuscript), a and
b; 1083 new configurations, protocol of `ftcs_control.py`.

* The step is sharp.  At each N, beta goes from -1.000 to a positive value (+0.1 ... +0.26, decaying too fast)
  between two neighbouring chi of the grid (ratio 1.05-1.09); no intermediate beta at all for N <= 128
  (fp16) and N <= 48 (bf16).  Just above the step the [1, 2] window stalls again (e.g. fp16 N = 8, chi = 0.90:
  +0.16 then -0.96), i.e. the mode decays until its amplitude leaves the binade, then locks.  At the largest N
  (fp16 192, bf16 64) beta becomes non-monotone above the step (-0.14 ... -0.26 at chi = 0.8-0.9).
* The step is not at chi = 0.5 and not at a fixed chi.  Variant d, chi* (beta = -1/2 crossing):

  | N | 8 | 12 | 16 | 24 | 32 | 48 | 64 | 96 | 128 | 192 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | fp16 chi* | 0.87 | 0.93 | 0.87 | 0.87 | 0.82 | 0.82 | 0.77 | 0.72 | 0.64 | 0.56 |
  | fp16 nu* | 7e-4 | 1.7e-3 | 2.8e-3 | 6.2e-3 | 0.010 | 0.023 | 0.039 | 0.082 | 0.13 | 0.26 |
  | bf16 chi* | 0.87 | 0.93 | 0.82 | 0.82 | 0.82 | 0.72 | 0.60 | | | |
  | bf16 nu* | 5.8e-3 | 0.014 | 0.021 | 0.047 | 0.083 | 0.16 | 0.24 | | | |

  chi* is 0.82-0.93 for nu below ~0.04 and falls to 0.56-0.60 at nu ~ 0.25.  At equal nu the two formats
  roughly agree (fp16 nu 0.26 / bf16 0.24: 0.56 / 0.60; at equal N they do not, N = 64: 0.77 / 0.60), so nu
  orders the drift better than N (the collapse fits barely separate them: rms 0.247 with nu, 0.250 with N).
* Exponent: OLS of ln chi* on ln nu*, both formats, variant d: q = -0.07 (95 % bootstrap over N, -0.10 ...
  -0.04); fp16 alone -0.07 (-0.11 ... -0.04), bf16 -0.09 (-0.15 ... -0.03).  Not a power law: local q ~ 0 for
  nu < 0.04 and ~ -0.17 between nu = 0.04 and 0.26.  So |q| <= 0.2 and of the opposite sign to the LBM's +1/2.
  Variants a and b give the same picture (b: -0.07; a: -0.11, with one low N = 8 point).
* The old collapse fit's chi* = 0.50 was the midpoint of the empty gap; with the gap filled the single
  logistic in chi fits poorly (rms 0.27, p at its cap) because the step position drifts with nu.
* Not tested: the U dependence.  A plausible reading (not checked) is that the stall needs the per-step
  decrement chi eps_u a to stay below half an ulp of the crest a over the whole window, i.e. chi* =
  max over the window of ulp(a)/(2 eps_u a), which lies in (0.5, 1] and depends on where U = 0.01 sits in its
  binade (2^-7/0.01 = 0.78).

### Consequences for the manuscript (for the writing session)

* "stagnates at a fixed chi, between 0.30 and 0.95" -> a sharp step at chi* = 0.82-0.93 for nu <= 0.04,
  drifting to 0.56-0.60 at nu ~ 0.25 (|q| <= 0.2, q <= 0).
* The Sec. on where the LBM keeps decaying while FTCS stagnates used the bracket 0.30-0.95; with chi*_FTCS
  ~ 0.85 at small nu the crossing nu ranges have to be recomputed.

## 3. Through omega = 1: beta, ghost fluctuations, and the mixed rounding

`scripts/omega_one.py` -> `results/omega_one.{md,json}` (host A tsp 83, needs `theory_lab.py` with `qmode` from
PR 25).  BGK shear wave, full equilibrium, the Table I protocol, 1-e-fold window; chi ~ 0.7, 1, 1.4, 2 and
omega = 0.5, 0.6, ..., 0.95, 0.98, 1, 1.02, 1.05, 1.1, 1.2, 1.3 (N rounded, so omega = 1 is hit exactly and chi
is within a few % of nominal).  gP = g_Pi of the TRT appendix (half the rms step-to-step change of Pi at one
node, ulp), median over the window; OU reference (2 (2 - omega))^-1/2 = 0.58 ... 0.85.  Variant split (the C
switch of PR 25: no mixed rounding of 4.5 c.u + 3) at chi ~ 1 and 1.4.  Together with sets Q and R above this
gives beta(omega) over 0.5 <= omega <= 1.996.

* beta(omega) at fixed chi has its minimum at omega ~ 1 and rises on both sides; for omega > 1 the rise is the
  chi/nu^q law (q = 1/2), for omega < 1 it is the return of Sec. 1.  The omega < 1 side is not smooth: at
  omega = 0.6 beta is higher than at 0.5 and 0.7 in every format and chi <= 1 (fp16 chi 0.7: -1.00, -0.27,
  -1.00; chi 1: -0.28, +0.00, -0.15).
* omega = 1 exactly is an isolated stall.  beta = -1.000 (s.e. 0) at omega = 1 for fp16 chi ~ 0.7, 1, 1.4 and
  bf16 chi ~ 0.7, 1.  At fp16 chi ~ 1.4 the neighbours decay: -0.21 at 0.98, -1.000 at 1, -0.41 at 1.02; gP
  0.54, 0.01, 0.49.  Not at chi ~ 2 (beta -0.04 / -0.07 at omega = 1, gP 0.57 / 0.64), nor at bf16 chi = 1.38
  (-0.54).
* Arithmetic reason: the collision is post = f_eq + rnd(rnd(sigma neq) - neq) with sigma = 2 - omega.  At
  omega = 1, sigma = 1 exactly, so the bracket is exactly 0 and post = f_eq: the state after collision is a
  function of the rounded moments only and carries no non-equilibrium memory.  Off 1, rnd(sigma neq) carries
  a rounding error of up to half an ulp of neq however small 1 - omega is.  That error is a dither source that
  vanishes only at omega = 1 exactly, which is consistent with the isolated stall.
* gP: decaying rows have gP 0.4-0.9, close to the OU value; stalled rows (beta <= -0.97) have gP <= 0.15.
  This correlation is partly circular (a locked state has no step-to-step change), so gP alone does not show
  cause.
* Mixed rounding (split variant):
  * For omega >= 0.98 at chi ~ 1 and 1.4, removing it stalls every row in both formats (beta = -1.000,
    gP <= 0.07), including rows where the full scheme decays (fp16 chi 1.4, omega 1.02-1.3: -0.25 ... -0.43).
    So for omega > 1 the mixed rounding of 4.5 c.u + 3 is the dither that lifts the stall, as in PR 25.
  * For omega < 1 the recovery largely survives without it. At chi ~ 1.4 split equals full within 0.06 for
    omega <= 0.85 in fp16 (bf16 within 0.2 at 0.9). At chi ~ 1 split recovers later, -0.63 / -0.05 / -0.49
    at omega 0.7 / 0.6 / 0.5 (fp16) against -0.15 / 0.00 / -0.28 for full, and stalls at 0.8-0.98.
* Mechanism statement:
  * Supported: at omega = 1 the collision output is exactly f_eq, the rounding noise of the relaxation term
    disappears, and the mode locks (beta = -1 exactly) at chi up to ~1.4 where omega = 0.98 and 1.02 still
    decay.
  * For omega > 1 the remaining dither is the mixed rounding of 4.5 c.u + 3.
  * The second half of the hypothesis is not supported as stated: that below 1 the recovery comes from the
    deviation relaxing monotonically without the sign flip. Below 1 the ghost fluctuations return to the OU
    level and the stall lifts even without the mixed rounding. So the dither for omega < 1 comes from the
    other rounded operations, carried with a positive factor 1 - omega. Why that suffices below 1 but not
    above 1 (where split stalls everywhere) was not tested.

## Caveats and what remains

* The omega >= 1 cut was chosen after the Q runs.  It is the range of all 36 manuscript points (omega >= 1.04)
  and a natural boundary, but the omega >= 1 intervals are conditional on it; the all-omega fit is in the table.
* X0 intervals are bootstrap over design points at U = 1e-2 only; the +-20 % scatter between amplitudes of the
  manuscript is not included.
* omega < 1 was mapped at chi = 0.7-2 only, U = 1e-2, BGK.  Whether TRT or the linear equilibrium move the
  omega ~ 1 minimum was not run.  Sec. 3 uses the PR 25 version of theory_lab.py; on main its script runs only
  after PR 25 is merged.
* FTCS: U = 1e-2 only; the drift of the step with nu has no derivation.
* Remaining: decide how the manuscript presents both regimes (the q = 1/2 law for omega >= 1, the return and
  the omega = 1 lock below), update Table I with the omega >= 1 numbers, and recompute the LBM-vs-FTCS crossing nu with the new
  chi*_FTCS(nu).
