# Quadratic-term controls: is the linear-equilibrium shift caused by the rounding of the u^2 terms?

Question (v9, mock referee): the linear-equilibrium scan (`notes/lineq-crossover.md`) raised the threshold 2-4x and
lowered q from 0.45 to 0.2-0.3, but dropping the u^2 terms also zeroes P_0, P_2, P_4 of the shear wave in shifted
storage and changes the rounding of the mass sum.  Does the rounding of the quadratic terms itself cause the shift?

## Controls

With P_i = L_i + Q_i, L_i = 3 c.u, Q_i = 4.5 (c.u)^2 - 1.5 u^2 (`theory_lab.Col(qmode=...)`, shifted int36, BGK, RNE):

* (A) exact-Q: every operation rounded as in the full scheme except Q_i, evaluated in fp64 from the rounded u and
  added to the rounded linear part, P_i = rnd(rnd(3 c.u) + Q_i).  Populations, mass sum and all other operations
  are unchanged; P_0, P_2, P_4 = -1.5 u^2 as in the full scheme.  Removed: the roundings inside Q and the mixed
  rounding of 4.5 c.u + 3 in the full sequence rnd(rnd(rnd(4.5 c.u) + 3) c.u).  With Q = 0, (A) is the linear
  equilibrium bit for bit.
* (B) only-Q-rounded: everything in fp64, populations stored in fp64, except the operations of Q_i, rounded to the
  target format in the order of the full scheme (rnd(rnd(rnd(4.5 c.u) c.u) - rnd(1.5 rnd(rnd(ux^2) + rnd(uy^2))))).

The default path is unchanged (`theory_lab` selftest bit-identical to `Fast`; the 97 full reruns equal the
`lineq_crossover` rows replica by replica).  `tests/test_quad.py` checks both modes against a vectorised reference
step built on `lbmlp.precision.round_nearest`.

## Runs

`scripts/quad_control.py`, 372 rows (S60 + EXT x {full, A, B}; TRT for A), the configurations, seeds, 16 replicas,
NE = 2 and windows of `scripts/lineq_crossover.py`; linear rows reused from `results/lineq_crossover.json` (same
initial states).  Host B (host A was loaded by the TGV and v8 bootstrap jobs), tsp on its own socket, 14 workers,
about 1 min wall; analysis (bootstrap) as a second tsp job.  Raw histories
`<data-root>/quad_raw/quad_control.jsonl` (not committed).

## Result (`results/quad_control.md`, figure `results/fig_quad_control.{pdf,png}`)

S60 + EXT, window [0.2, 1]; q profiled (95 % LR), X0(1/2) = threshold of chi / sqrt(nu) with configuration
bootstrap 16-84 %:

| equilibrium | prec | q (95 % LR) | X0(1/2) (16-84 %) | chi* at omega = 1.5 |
|---|---|---|---|---|
| full | fp16 | 0.45 [0.40, 0.50] | 3.26 (2.83-3.69) | 0.77 |
| (A) exact-Q | fp16 | 0.45 [0.40, 0.50] | 5.86 (5.54-6.13) | 1.37 |
| linear | fp16 | 0.30 [0.30, 0.30] | 14.0 (13.2-14.9) | 2.44 |
| full | bf16 | 0.45 [0.35, 0.50] | 4.53 (4.11-4.86) | 1.06 |
| (A) exact-Q | bf16 | 0.30 [0.25, 0.35] | 7.51 (6.83-8.06) | 1.63 |
| linear | bf16 | 0.20 [0.20, 0.25] | 9.93 (9.01-11.2) | 1.93 |
| (B) only-Q | both | no threshold: \|beta\| <= 0.005 in all 97 configurations | | |

Paired beta, S60 (same initial state, replica means per configuration, sign-flip test over configurations):

* A - full: fp16 -0.141 [-0.205, -0.083], 29 / 48 configurations below -3 s.e., none above, p < 5e-6 (no sign
  pattern of 200000 as extreme), Wilcoxon p = 2e-8; bf16 -0.228 [-0.338, -0.127], 9 / 12 below, p = 0.001.
* linear - full: fp16 -0.480, bf16 -0.343.  A - linear: fp16 +0.339 (33 / 48 above +3 s.e.), bf16 +0.114
  (5 / 12), both p < 0.003.
* Fraction of the linear shift reproduced by A: in ln X0(1/2), 0.40 (fp16) and 0.64 (bf16); in paired beta, mean
  0.29 / 0.66, median per configuration 0.13 / 0.79.

TRT at omega = 1.5, (A): chi* = 0.64 / 1.29 / 1.28 (fp16) and 1.34 / 1.79 / 1.67 (bf16) for sigma_m = 0.1 / 0.5 / 1;
full 0.38 / 0.60 / 0.83 and 0.57 / 1.17 / 1.48; linear 1.66 / 2.30 / 2.10 and 1.57 / 1.99 / 1.87.  A lies between
full and linear at every sigma_m; its sigma_m spread (2.0x fp16, 1.3x bf16) is between those of full (2.1x, 2.6x)
and linear (1.4x, 1.3x).

## Answer

* The rounding of the u^2 terms is a cause, not the whole cause.  Removing only the roundings inside Q (A) raises
  the threshold significantly and in the same direction as the linear equilibrium (fp16 X0 3.3 -> 5.9, bf16
  4.5 -> 7.5), but A reproduces only part of the linear shift: about 40 % (fp16) and 65 % (bf16) in ln chi*.
  The rest comes from the other changes the linear equilibrium makes (the zeroed P_0, P_2, P_4 and the changed
  rounding of the mass sum), so A - linear is also significant.
* q: in fp16, A keeps q = 0.45, the full-equilibrium value; the drop to 0.30 is not caused by the Q roundings.
  In bf16, A has q = 0.30, between full (0.45) and linear (0.20).  The claim "the u^2 rounding creates the steep
  nu dependence" is not supported for fp16 and only partly for bf16.
* (B) rounding Q alone in an otherwise fp64 scheme is harmless: |beta| <= 0.005, no frozen replica.  The Q
  roundings act only on top of the 16-bit storage and arithmetic; they do not create stagnation by themselves.
* Reading for the paper: "rounding the quadratic terms acts as an internal dither that lowers the threshold"
  survives in a weaker form (it lowers chi* by 1.6-1.8x at fixed everything else); "it creates the steep nu
  dependence" should be dropped.

## Caveats

* A also removes the mixed rounding rnd(4.5 c.u + 3), where the quadratic information is cut at ulp(3); A cannot
  separate it from the roundings of Q proper, and B's order omits it (no fused "+3" in fp64).
* bf16 has 26 configurations (12 in S60); its q intervals are wide in S60 alone (A 0.25-0.90 bootstrap).
* The fits are a step-like crossover for A as for linear (rms 0.11-0.15 at q = 1/2); X0 rests on the configurations
  near the threshold, which the U scans at chi = 1.1 dominate in fp16.  A is not monotone in U there (beta from
  -0.42 to -1.00 over U = 0.0025 ... 0.04 at N = 64), as full and linear are not.
* chi for B is the nominal target-format chi; B never stagnates, so no threshold is defined.

# Follow-up: decomposition of the full-to-linear gap, bf16 coverage, BGK at fixed omega

`scripts/quad_control.py --only DEC,BX,BGK` (1259 rows, host A tsp 72-74, about 50 min wall on 14 workers) and
`--decomp` (`scripts/quad_decomp.py`, host A tsp 82); `results/quad_decomp.md`, `results/fig_quad_decomp.{pdf,png}`.
Raw `<data-root>/quad_raw/quad_control.jsonl` (the first 372 rows also on host B).  The BGK section
and the C - A / A+E - A rows of the paired table were added afterwards from the same data and saved fits
(`--decomp-bgk`), without rerunning the bootstrap.

## Variants (same configurations, seeds and initial states as A)

* (C) no mixed rounding: P_i = rnd(rnd(3 c.u) + rnd(rnd(rnd(4.5 c.u) c.u) - b)), Q rounded as in the full scheme
  (same c.u and b) but not fused with the +3.  full -> C removes only the mixed rounding rnd(4.5 c.u + 3)
  (Q cut at ulp(3)); C -> A removes Q's own roundings.
* (E) mass sum m and R, drho, rho in fp64.
* (D) P_0, P_2, P_4 = rnd(3 c.u) as with the linear equilibrium (and AD, DE, ADE): **invalid**.  Dropping Q in
  only those directions breaks sum_i K_i P_i = 0, a mass source of about 1.5 u^2 rho (K_0 + 2 K_2) per node and
  step.  `scripts/quad_mass_check.py` (`results/quad_mass_check.txt`, N = 32, omega = 1.8, 2000 steps, column
  mass about 1152): D +70 (fp16) and +49 ... +61 (bf16), against |dM| <= 0.11 for full, A, E and linear in
  fp16.  D runs therefore never stagnate in fp16 (min beta -0.42) and grow in bf16 (beta < -1).  A
  mass-conserving variant would still change the second moment, so no D' was built.
* bf16 coverage: block BX adds 38 configurations (chi 0.5 / 0.75 / 1.25 / 2.5 on the chi_rows grid, U scans at
  (22, 1.5) and (12, 1.8)), all equilibria incl. linear: bf16 S60 + BX = 50 rows, + EXT = 64.

## Fits (fp16 S60 + EXT, 71 rows; bf16 S60 + BX + EXT, 64 rows)

| | fp16 X0(1/2) (16-84 %) | fp16 q (95 % LR) | bf16 X0(1/2) (16-84 %) | bf16 q (95 % LR) |
|---|---|---|---|---|
| full | 3.26 (2.78-3.74) | 0.45 [0.40, 0.50] | 4.49 (4.27-4.66) | 0.45 [0.40, 0.50] |
| (C) no mixed +3 | 5.95 (5.71-6.27) | 0.45 [0.40, 0.50] | 7.53 (7.18-7.89) | 0.35 [0.35, 0.40] |
| (A) exact-Q | 5.86 (5.57-6.16) | 0.45 [0.40, 0.50] | 7.57 (7.19-7.94) | 0.35 [0.30, 0.40] |
| (E) mass fp64 | 4.00 (3.56-4.33) | 0.40 [0.30, 0.45] | 4.34 (3.87-4.71) | 0.65 [0.45, 0.90] (rms 0.28) |
| A+E | 6.99 (6.66-7.44) | 0.40 [0.35, 0.45] | 8.36 (7.92-8.83) | 0.35 [0.30, 0.40] |
| linear | 14.0 (13.3-14.9) | 0.30 [0.30, 0.30] | 11.3 (10.8-11.9) | 0.15 [0.15, 0.20] |
| (B) only-Q | no threshold | | no threshold | |

## Attribution of the shift in ln X0(1/2) (paired bootstrap 95 %; share of full -> linear)

| step | fp16 d ln X0 | share | fp16 d q | bf16 d ln X0 | share | bf16 d q |
|---|---|---|---|---|---|---|
| full -> C: mixed rounding of 4.5 c.u + 3 | +0.60 [+0.38, +0.85] | 0.41 | +0.00 [-0.45, +0.25] | +0.52 [+0.42, +0.63] | 0.56 | -0.10 [-0.20, +0.05] |
| C -> A: Q's own roundings | -0.02 [-0.05, +0.01] | -0.01 | +0.00 [-0.05, +0.05] | +0.01 [-0.02, +0.03] | 0.01 | +0.00 [-0.05, +0.00] |
| A -> A+E: mass sum fp64 | +0.18 [+0.09, +0.28] | 0.12 | -0.05 [-0.20, +0.10] | +0.10 [+0.05, +0.14] | 0.11 | +0.00 [-0.05, +0.10] |
| A+E -> linear: the Q values themselves | +0.69 [+0.57, +0.82] | 0.48 | -0.10 [-0.25, +0.00] | +0.30 [+0.21, +0.43] | 0.33 | -0.20 [-0.35, -0.05] |
| total full -> linear | +1.46 [+1.21, +1.71] | 1 | -0.15 [-0.60, +0.05] | +0.93 [+0.80, +1.06] | 1 | -0.30 [-0.40, -0.15] |
| full -> E alone | +0.21 [+0.05, +0.37] | 0.14 | -0.05 [-0.60, +0.15] | -0.03 [-0.22, +0.11] | -0.04 | +0.20 [-0.05, +0.45] |

Paired beta (replica means per configuration; fp16 S60, 48 configurations; bf16 S60 + BX, 50):

* C - A: fp16 -0.006 [-0.020, +0.006], sign-flip p = 0.47; bf16 +0.001 [-0.011, +0.012], p = 0.93.  C - full:
  fp16 -0.146 (29 / 48 below -3 s.e.), bf16 -0.254 (36 / 50), both p < 5e-6.  **The mixed rounding of
  4.5 c.u + 3 carries all of A's effect; Q's own roundings carry none.**
* E - full: fp16 -0.089 [-0.119, -0.059], 25 / 48 below -3 s.e., p < 5e-6; bf16 +0.040 [-0.036, +0.127],
  p = 0.33.  A+E - A: fp16 -0.085 (p = 7e-5), bf16 -0.057 (p = 1e-4).  Computing the mass sum exactly *raises*
  stagnation, so the rounding of the mass sum lowers it (another dither-like contribution), significant in fp16
  alone and in both formats on top of A.
* linear - (A+E): fp16 -0.254, bf16 -0.159 (both p < 5e-6).

## BGK at fixed omega (N scans, U = 0.01, TRT N grid)

chi*_h, model-free (first fall to beta = -1/2 coming from large chi_h):

| prec | omega | full | (A) | linear | TRT sigma_m = 0.5 (full / A / linear) | global fit X0(q) nu^q (full / A / linear) |
|---|---|---|---|---|---|---|
| fp16 | 1.5 | 0.66 | 1.27 | 2.22 | 0.60 / 1.29 / 2.30 | 0.77 / 1.37 / 2.44 |
| fp16 | 1.9 | 0.33 | 0.57 | 1.80 | - | 0.34 / 0.60 / 1.40 |
| bf16 | 1.5 | 1.08 | 1.78 | 1.94 | 1.17 / 1.79 / 1.99 | 1.05 / 1.61 / 1.91 |
| bf16 | 1.9 | 0.47 | 0.82 | 1.04 | - | 0.46 / 0.84 / 1.45 |

* At fixed omega = 1.5, plain BGK agrees with the TRT sigma_m = 0.5 rows (same rates, different rounding
  sequence) within 10 % and with the global BGK fits within 15 % (fp16 full 0.66 against 0.77).
* Two-point q from omega = 1.5 and 1.9 (nu ratio 6.3): full 0.38 (fp16) / 0.46 (bf16), A 0.44 / 0.42,
  linear 0.11 / 0.34; model-free and consistent with the global fits for full and A.
* fp16 at omega = 1.9 is not monotone at small chi_h: beta -0.64 at N = 48, then +0.95 / +0.89 at N = 56 / 64
  (faster than exact decay), A +0.32 at N = 96; the crossover fits there are meaningless (p at the edge), the
  model-free crossing uses the monotone large-chi part only.

## Answer (follow-up)

* Of the full -> linear shift in ln chi*, the mixed rounding rnd(4.5 c.u + 3) accounts for 41 % (fp16) and 56 %
  (bf16); Q's own roundings for 0 %; the mass-sum rounding for 11-12 % (after A); the remaining 48 % / 33 % is
  the effect of the quadratic terms being present at all (exact values), which cannot be separated from the
  O(u^2) equilibrium momentum flux: the linear equilibrium is a different model at O(Ma^2).
* fp16's q drop from 0.45 to 0.30 is carried by none of the roundings (full -> A -> A+E: d q = 0.00, -0.05); it
  sits in the remainder A+E -> linear (-0.10 [-0.25, 0.00]).  In bf16 the mixed rounding lowers q by about 0.10
  (A 0.35) and the remainder by 0.20.
* The internal-dither statement can be made precise: the rounding that matters is where the quadratic
  information meets the +3 (cut at ulp(3)), and the mass-sum rounding acts the same way more weakly.

## Caveats (follow-up)

* The mass check also shows that the full equilibrium in bf16 does not conserve column mass exactly (-9 of 1152
  over 2000 steps at N = 32, omega = 1.8), whereas linear does (|dM| < 0.002); A drifts in 2 of 4 replicas.
* E in bf16 fits poorly (rms 0.28, q interval 0.45-0.90); its X0 is not different from full.
* bf16 linear q changes with the added rows (S60 + EXT 0.20, S60 + BX + EXT 0.15).
