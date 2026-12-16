# Is the 16-bit BGK collision the integer recursion j* = RN((sigma_hat - 1) j)?

Script `scripts/intmap.py`; tables `results/intmap_{census,band,steps}.{md,json}`; runs
`results/intmap_{census,band,steps}.jsonl.gz`; figures `results/fig_intmap_{census,band,steps}.{pdf,png}`.
Registration of WP3: `notes/intmap-prereg.md`, commit 1212bda (pushed before any WP3 run).  Notation as the
manuscript: chi = nu k^2 dt / eps_u, beta, chi* (beta = -1/2), sigma_hat = fl(2 - omega).

## 1. Setup

* **Scheme.** The production column kernel (`theory_lab.run_col`, default switches): BGK shear wave, shifted int36
  storage, sigma form, full equilibrium, RNE, every operation rounded to the format.
* **Collision of one population.** neq = RN(G - G_eq), v = RN(RN(sigma_hat neq) - neq), G* = RN(G_eq + v).
  * If G and G_eq share a binade (spacing u), neq = j u with integer j.
  * If G* stays in that binade too (the *integer domain*), the single-rounded update gives
    G* = G_eq + RN((sigma_hat - 1) j) u, ties to even on the absolute grid.
* **Instrumentation.** `census_col` repeats the kernel's operations and counts, per step and population:
  * j, binade agreement, identity, erasure (j != 0, G* = G_eq), exact ties of the final addition;
  * d = (G_eq(t, y - c) - G_eq(t + 1, y)) / u, the forcing of j(t + 1, y) = j*(t, y - c) + d.
  * The state stays bit-identical to `run_col` and to `lbmlp.fast.Fast` (selftest, fp16 and bf16).
* **Phases.** Each run (16 replicas, U = 1e-2, to lambda_64 t = 2) is cut into 40 blocks.  A block of one replica is
  *stalled* if its decay rate is below 0.1 lambda_64 and *decaying* above 0.5; the first block is dropped.
* **Reproduction.** The census ran on the PC; 35 of its 104 rows were rerun on host B, with identical counters and
  states (the amplitude projection differs by 1e-16).

## 2. WP1: the identity

Grid: fp16 and bf16; omega in {0.6, 0.8, 0.95, 0.98, 1, 1.0026, 1.005, 1.02, 1.1, 1.3, 1.5, 1.7, 1.9}; chi0 in
{0.5, 1, 1.4, 2}.  Means over configurations and phases (`results/intmap_census.md` has every row):

| | fp16 | bf16 |
|---|---|---|
| G* = single-rounded BGK update | 94.8 % | 91.9 % |
| integer domain (G, G_eq, G* in one binade) | 87.1 % | 70.3 % |
| identity, inside the domain | 96.1 % | 96.8 % |
| failure: G and G_eq in different binades | 10.9 % | 26.4 % |
| failure: G* leaves the binade | 1.9 % | 3.3 % |
| failure: double rounding of the bracket (in the domain) | 3.3 % | 2.2 % |
| final addition an exact tie | 12.4 % | 13.6 % |
| median abs j | 17-48 | 2-7 |
| abs d <= 1 ulp | 22 % | 25 % |

* **The identity holds**, at the level the referee found: 94.8 % (fp16) and 91.9 % (bf16) of all populations x
  steps get exactly the single-rounded update; 100 % at sigma_hat = 1.
* **Where it fails.**
  * Binade crossings dominate: 20 % (fp16) and 38 % (bf16) of the diagonal populations have G and G_eq in
    different binades.  The diagonal deviations are the smallest and change sign along the wave, so they sit near
    zero, where binades are narrow.  Rest and axis populations: 4 % (fp16), 13-18 % (bf16).
  * Double rounding of the bracket: 2-4 %.  v is rounded at its own ulp, which for |v| of tens to hundreds of u is
    u/2, u/4, ...; G_eq + v then lands exactly on a half-grid point with probability ulp(v)/u.  These are the
    12-14 % ties of the final addition.  The exact map predicts ties for < 0.1 % of populations, except at
    representable x = a / (2c) (40 % at sigma_hat = 1/2, where every odd j ties).
* **j is not small.** In fp16 the median |j| is 17-48 ulp: 0.25-0.31 k / eps_u near omega = 1 in every phase,
  falling with omega from 0.5 k / eps_u at omega = 0.6 to 0.07-0.1 at 1.9 (Fig. (b)).  j is the gradient term of
  the equilibrium, G_eq(y - c) - G_eq(y) ~ k G_eq, in ulp of G_eq, so it does not depend on U to leading order.  In
  bf16 the median is 2-7.
* **The recursion is forced, not zero-input.** d is of the size of j (|d| <= 1 for 8-36 % of populations, mostly
  rest and axis ones).  The dead band and zero-input limit cycles of a recursive filter describe the free decay of
  j; here every step adds a forcing as large as j itself, so the dead-band picture applies only to the small-j
  populations (rest and y-axis).
* **Erasure is |sigma_hat - 1| j < 1/2.** The measured erased share equals the share with |RN((sigma_hat - 1) j)|
  = 0 within 6 points everywhere.  In fp16 it is a function of X = |sigma_hat - 1| k / eps_u: about 85 % at X =
  0.2-0.4, 25-40 % at X = 1.5-3 (Fig. (a)).  The referee's numbers are reproduced (fp16, chi 1.4: 100 % at omega
  = 1, 80 % at 1.0026, 65 % at 1.005, 20-37 % at 1.02, 19 % at 1.1).
* **Erasure does not decide the stall.**
  * omega = 1 erases 100 % of the non-equilibrium and still decays at chi = 2 (fp16 and bf16; bf16 chi = 1.4 is
    mostly decaying too).
  * omega = 1.1 is fully stalled on fp16 chi = 1 with 4 % erased, and omega = 0.8 (chi = 0.5) with 3 %.
  * At omega = 1 the collision returns G_eq exactly and the shear wave is the FTCS stencil with nu = 1/6; whether it
    stalls is decided by the rounding of the moments and of G_eq, not by the collision.

## 3. WP2: the band around omega = 1

* **Design.** fp16 and bf16; omega = 1 +- {0, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 3e-2, 5e-2}; every N within +-6 of the
  nominal N of chi0 = 1, 1.2, 1.4, 1.7 (so chi runs over 0.9-2.0 in fp16 and 0.75-2.7 in bf16); U = 0.0025 ...
  0.04; 16 replicas, tag B.  4695 runs.  chi* from a logistic fit of beta against ln chi per (omega, U), 95 %
  bootstrap over runs (`results/intmap_band.md`, Fig. `fig_intmap_band`).
* **chi*(omega), U pooled.**
  * fp16: 1.33 (1.32-1.37) at omega = 1; 1.32-1.33 everywhere on 0.995 <= omega <= 1.05; falling below omega = 1 to
    1.30 (0.99), 1.27 (0.98), 1.19 (1.18-1.22) at 0.95.
  * bf16: 1.44 (1.37-1.47) at omega = 1; 1.42-1.45 on 0.99 <= omega <= 1.05; 1.38 (0.98), 1.33 (1.28-1.38) at 0.95.
  * The chi of complete stall (beta = -0.95) is 0.88-0.99 (fp16) and 0.88-1.02 (bf16) at every omega, with
    overlapping intervals.
* **omega = 1 is not distinguishable from its neighbours, at any chi.**
  * Paired at the same (N, U), beta(1) - beta(1 +- 1e-3 or 2e-3) has mean -0.008 ... +0.018 and s.d. 0.04-0.05
    (median z between -0.1 and +0.4), in both formats.  At omega = 1.005 the mean is +0.009 (fp16) and +0.013 (bf16), at 0.995 -0.030 and -0.005.
  * The paired difference grows smoothly with |omega - 1| and changes sign with it, as the change of chi between the
    two runs (nu changes with omega at fixed N) predicts.  There is no feature at sigma_hat = 1.
  * In bf16, omega = 0.998-1.001 store sigma_hat = 1 exactly, and 1.002-1.005 store 0.996: the same beta.
* **No complete-stall band.**  At fixed chi the share of stalled runs (beta <= -0.95) is flat over the window,
  apart from the omega < 1 side opening up (e.g. fp16, chi 0.95-1.05: 0.67 at omega = 0.995-1.005, 0.27 at 0.95, 0.47 at 1.05).
  Stall at a given chi depends on N and U, not on |1 - sigma_hat|.  A half-width cannot be defined; the band of the
  referee's runs is the whole stalled region chi < chi*, cut at one N.
* **The erasure prediction fails.**  sqrt(eps_u / (6 chi)) = 0.008 (fp16) and 0.022 (bf16) at chi = 1.4.  Over the
  window the erased share falls from 100 % to about 20 % (Sec. 2), but chi* on the omega > 1 side moves by at most
  0.02 (fp16) and stays within its interval (bf16).  The omega < 1 side does change, but monotonically over 0.05,
  with no edge at the predicted scale.
* **Amplitude.** chi* depends on U, non-monotonically (all five U have the same significand, 0.01 x 2^m):
  * fp16 at omega = 1: 1.38, 1.30, 1.45, 1.27, 1.19 for U = 0.0025 ... 0.04 (intervals about +-0.04);
  * bf16 at omega = 1: 1.24, 1.40, 1.44, 1.30, 1.69.
  * The pattern is the same at every omega of the window.  It is not the monotone U dependence of a rule
    "chi x amplitude = const".

## 4. WP3: step positions (registered)

* **Registration.** `notes/intmap-prereg.md`, commit 1212bda (pushed before the first run).  Positions x =
  sigma_hat - 1 = a / (2c): predicted to step for c <= 3 (halves, quarters, sixths), not for c = 4, 5 and 6 random
  omegas per format.  Lines chi0 = 0.6, 1.1, 1.6, 2.4; N fixed per position; two-sided detrended jump J across the
  stored-sigma plateau; unit of evidence the position.  1512 runs on host B, scored exactly as registered
  (`results/intmap_steps.md` has the position x line table; Fig. `fig_intmap_steps`).  No deviation.
* **Verdict: partly supported in both formats, so partly supported overall.**
  * fp16: 5 of 8 S positions step, 1 of 19 controls.
  * bf16: 4 of 8 S positions step, 2 of 19 controls.
* **What steps.**
  * Halves (x = +-1/2: omega = 1.5, 0.5) step in both formats, on 8 of 8 lines in fp16 and 6 of 8 in bf16.
  * Quarters step in fp16 at all three (omega = 1.75, 1.25, 0.75; every non-saturated line).  In bf16, omega = 1.25
    and 0.75 step (2 lines each) and omega = 1.75 does not (bf16 also showed no step there in the earlier map).
  * Every positive jump at halves and quarters is upward with increasing omega (18 of 18 in fp16, 10 of 10 in bf16),
    as registered before (notes/kinetic-prereg.md).
* **What the recursion added, and failed.**
  * The sixths (sigma_hat = 1/6, 5/6, 7/6), the new prediction, do not step: 0 of 6 position-format pairs; 4 of 20
    non-saturated lines pass the line criterion.  The steps at sixths in a referee's quick runs are not reproduced
    with N held fixed.
  * Eighths (controls): 6 of 7 positions do not step in either format.  sigma_hat = 13/8 (omega = 0.375) steps in
    both, below omega = 1/2, where beta changes violently anyway.
  * The tenths do not step.  Random omega: fp16 0 of 6; bf16 1 of 6 (omega = 0.562, downward on 3 lines,
    J = -0.05 to -0.09).  In fp16 two random positions near omega = 0.55 have J = -0.86 and -0.93 on chi0 = 0.6
    (one line only): the ragged edge of complete stall below omega = 0.6 is not tied to any threshold.
* **Secondary analyses (registered).**
  * (e1) Strength falls with c: Spearman -0.80 (fp16, one-sided p < 5e-5) and -0.60 (bf16, p = 6e-4).  This is
    carried by halves and quarters against the rest.
  * (e2) Ties: at representable positions the value on the plateau lies between the two sides (median phi 0.66
    in fp16, 0.60 in bf16), as predicted by ties-to-even on the plateau, and as `notes/fp32-map.md` saw in
    binary32.  The non-representable control of this test failed: only 3 positive pairs per format, median phi
    0.32 and 0.47, inside [0.2, 0.8] where the prediction said outside.
  * (e3) Sign: upward at halves and quarters; mixed elsewhere.  The naive effective-viscosity reading of the
    recursion predicts downward.
* **Robustness.**  Without eighths in the control set the verdicts do not change.  With the raw 2e-3 jumps fp16
  stays partly supported and bf16 becomes supported (6 of 8 S, 3 of 19 controls).
* **Exploratory, not registered.**  In fp16 near omega = 1.8-1.9 the jumps are small, significant and graded:
  mean J = 0.040 at 1/6, 0.020 at 1/8, 0.016 at 1/10, 0.000 at the two random positions near 1.77 (z up to 7 at
  1/6, below the registered 0.05).  The ratio 1 : 0.5 : 0.4 resembles the census weights 1 : 0.6 : 0.3.  It is a
  hint for a follow-up with more replicas, not evidence.

## 5. WP4: first look (no new runs)

* **Question.** For omega > 1, is the stall "the non-equilibrium (or ghost) content inside the dead band
  D = 1/(2(2 - omega)) ulp of the zero-input recursion"?  Does that give chi*(omega) without the rule
  "chi x amplitude = const"?
* **Non-equilibrium content: fails clearly.**
  * The census gives median |j| = 17-48 ulp in fp16 (2-7 in bf16) at omega > 1, in stalled and decaying blocks
    alike; D <= 5 for omega <= 1.9.  The non-equilibrium is never inside the dead band, stalled or not.
  * Its size is j ~ c(omega) k / eps_u with k = (chi eps_u / nu)^1/2, so "j = D" gives
    chi* = nu eps_u (D / c)^2: proportional to eps_u, and independent of U.  The binary32 map
    (`notes/fp32-map.md`) has the same prefactor as binary16 over 13 binades of eps_u, and WP2 finds chi* depending
    on U.  Both contradict the criterion.
* **Ghost content (the measured g of `results/kinetic_runs.jsonl`): circular and incomplete.**
  * For 1 < omega <= 1.5, "g < D" and "beta < -1/2" agree in 46 of 48 rows (both formats, chi0 0.7-2).
  * For omega >= 1.7 they agree in 2 of 16: g < D in every row (D = 1.7 and 5.0), including rows that decay at
    nearly the fp64 rate.
  * g is measured on the run itself and is small because the run is stalled; it is not an input.  The natural input,
    the free OU amplitude (2(2 - omega))^-1/2, is independent of chi, so it cannot set a chi threshold either
    (it is above D for omega < 1.5 and below it for omega > 1.5).
* **Reading.** The dead band of the zero-input recursion does not reproduce chi*(omega) for omega > 1, nor its
  dependence on U or eps_u.  Not pursued further before the report.

## What it means for the manuscript

* **Established.**
  * The collision of the 16-bit scheme is, for 92-95 % of populations x steps, the single-rounded BGK update, and
    inside the integer domain (70-87 %) the quantised map j* = RN((sigma_hat - 1) j).  The failures are binade
    crossings of the small diagonal deviations (dominant), crossings by the update and double rounding of the
    bracket (2-4 % each).  This is a clean, citable description of what the collision does.
  * The erased share of the non-equilibrium is the share with |(sigma_hat - 1) j| < 1/2 and collapses on
    |sigma_hat - 1| k / eps_u in fp16.  That explains the referee's erasure numbers.
  * Steps at halves and quarters of sigma_hat are confirmed once more on fresh lines with N held fixed, upward with
    omega, with intermediate values on the plateau.  Their strength falls with the denominator.
* **Failed.**
  * The recursion is not a dead-band (zero-input) system: j is tens of ulp in fp16 and the forcing d is as large.
  * Erasure does not decide the stall: full erasure at omega = 1 decays at chi = 2, and 4 % erasure stalls at
    omega = 1.1.
  * No band around omega = 1: chi* is flat on 0.995-1.05, omega = 1 equals its neighbours in paired runs, and
    the predicted half-width sqrt(eps_u / (6 chi)) has no counterpart.  The manuscript's isolated stall at
    omega = 1 should be dropped, not re-explained.
  * The new step positions (sixths) do not step.  The recursion does not predict the sign of the steps.
  * WP4 (first look): the dead band does not give chi*(omega) for omega > 1; it would make chi* scale with eps_u
    and not with U, against the binary32 map and against WP2.
* **Reading.**  The integer recursion is a correct local description of the collision but does not carry the
  paper: it does not explain the stall, the band or the threshold law, and it predicts no step beyond the
  registered quarters that survives a registered test.  A manuscript can use it for the step structure in
  sigma_hat (halves > quarters, ties on representable plateaus) and for the erasure numbers, and should say that
  chi* near omega = 1 depends on chi, N and U (non-monotonically), not on |1 - sigma_hat|.
