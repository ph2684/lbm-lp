# RZ scan with matched RNE and SR

Follows `notes/rz-feasibility.md` section 3.  Scripts: `scripts/rz_scan.py` (scan),
`scripts/rz_theory.py` (per-operation accounting), `scripts/rz_figure.py` (figure).
Results: `results/rz_scan.{md,json}`, `results/rz_theory.{md,json}`,
`results/fig_rz_scan.{pdf,png}`.  Raw series (not committed):
`<data-root>/rzscan/raw/rz_scan.jsonl`.

## 1. Setup

Shifted storage, sigma form, int36, compiled kernel; every op rounded with the
same mode.  Same grid as the stagnation S scan:

- shear wave, N = 16, 32, 64, 128, 16 iid replicas;
- TGV, N = 16, 32, 64, 4 replicas;
- omega = 1.5, 1.8, 1.9, 1.95, 1.99; fp16 and bf16; RNE, SR and RZ at every point;
- U scan: RZ shear, N = 32, omega = 1.5 and 1.9, U = 0.005 and 0.02 (plus U = 0.01 from the main grid).

The replicas are iid: the exact initial state is dithered below one ulp.  beta_1
compares the first passage of A/A0 through e^-1 with fp64.  chi = nu |k|^2 / eps_u.
The run is 218 jobs plus fp64 references and took 22 core-h on host A (18 workers, 2 h).

## 2. Signed error vs chi (figure, panel a)

| rounding | sign of beta | size |
|---|---|---|
| RZ | always +, at all 70 grid points and the 8 U-scan points | beta = c/chi |
| RNE | + at chi < ~0.03 | stall (beta -> -1) near chi ~ 1, as in the stagnation scan |
| SR | either sign | \|beta\| <= 1e-2 for chi > 0.03, within the replica noise |

For RNE at small chi, read beta_1 together with beta_3 and the window fit
before giving a sign.  This scan does not settle it.

## 3. Fitted RZ law beta_1 = c/chi

c = beta_1 chi, mean over the N of a (flow, format, omega) cell.  The ranges are
in `results/rz_scan.md`.

| omega | shear fp16 | shear bf16 | TGV fp16 | TGV bf16 | all (s.d.) |
|---|---|---|---|---|---|
| 1.5 | 10.16 | 10.39 | 10.12 | 10.22 | 10.23 (0.13) |
| 1.8 | 12.32 | 12.61 | 12.35 | 12.42 | 12.43 (0.21) |
| 1.9 | 13.05 | 13.35 | 13.05 | 13.17 | 13.16 (0.21) |
| 1.95 | 13.33 | 13.54 | 13.40 | 13.49 | 13.44 (0.15) |
| 1.99 | 13.63 | 13.65 | 13.75 | 13.73 | 13.68 (0.15) |

- c does not depend on chi: |dc/d ln chi| <= 0.16 over up to 2.5 decades of chi.
- c is the same for shear and TGV, and for fp16 and bf16, to within 3%.
- c does depend on omega.  It grows by 34% from omega = 1.5 to 1.99.

## 4. U dependence

Shear N = 32 under RZ, same chi:

| omega | format | U = 0.005 | U = 0.01 | U = 0.02 |
|---|---|---|---|---|
| 1.5 | fp16 | 9.88 | 10.1 | 10.1 |
| 1.5 | bf16 | 10.6 | 10.3 | 10.3 |
| 1.9 | fp16 | 12.7 | 13.1 | 13.1 |
| 1.9 | bf16 | 13.4 | 13.3 | 13.3 |

c changes by at most 3% over a factor of 4 in U.  This is the scale-free behaviour
expected, because every bias is relative and the values stay far from subnormals.

## 5. c(omega) from a per-operation count

`scripts/rz_theory.py` steps the shear wave (N = 32, 4 replicas) with every
op under RZ.  From the same state it also

- injects each op's own RZ error into an otherwise fp64 step;
- projects the change on the left eigenvector of the linear fp64 step for the shear mode.

The single-op sum c_sum reproduces the measured step c_total to within 0.3%.
It also matches the scan c to within 2.5%.  So the over-decay is first order and
additive over the ops.

Each op contributes c_k = kappa_k s_k:

- kappa_k is the mean relative shrink of its result in units of eps_u.  It is ln 2
  for a uniform mantissa and 0 if the result is exact.
- s_k is the sensitivity of the mode to a relative shrink of that result.

**Sensitivities (exact, from the op chain).**

- The post-collision store has s = 1.
- Every op on the equilibrium side has s = omega times the fraction of the mode
  amplitude it carries:

| op | s / omega |
|---|---|
| j_x partial sums | 25/6, i.e. (24+27+30+33+36)/36 |
| u_x = j_x/R | 1 |
| rho = R/36 | 1 |
| diagonal c.u | 1/3 |
| a = 4.5 c.u + 3 | 1 |
| a c.u | 1 |
| P | 1 |
| rho P | 1 |
| drho + rho P | 1 |
| total | 23/2 |

- Some ops carry no sensitivity:
  - The neq side, j_y, the moment sums and u^2 have s of about 0.
  - The R = 36 + m error cancels between u and rho.
  - The K and +-1 products are exact.
- The TGV chain is symmetric: its j_y sums give the same 25/6, so c is the same.

**Shrinks (measured).**

- If every kappa were ln 2, then c = ln 2 (1 + 23 omega/2).  This is 25% too high
  (dashed line, panel b).
- The shortfall comes from results that need no rounding.
  - rho = R/36 is exact 67-75% of the time, so rho P is often exact and kappa is about 0.3.
  - The j_x partial sums add operands of similar size: kappa = 0.61, with 21% exact.
  - The post store is exact 56% of the time at omega = 1.5 and 28% at omega = 1.99, so kappa_post runs from 0.35 to 0.69.
  - The other equilibrium-side ops have kappa = 0.66 to 0.70.

**Result.**

- c = kappa_post + B omega, with B = sum kappa_k s_k / omega = 6.6 +- 0.05.
- B is the same at every omega and in both formats.
- This gives 10.0 at omega = 1.5 and 13.6 at omega = 1.99, against 10.2 and 13.7 from the scan.

**Not derived.**

- kappa_post(omega).  The exact fraction of the post store tracks it qualitatively.
  A closed form would need the distribution of the low bits of G_eq + (1 - omega) neq.
- kappa_jx = 0.61.  It would follow from the exponent distribution of the partial-sum operands.

## 6. Open

- Forced flows under RZ (Poiseuille / Kolmogorov steady state).
- Closed forms for kappa_post(omega) and kappa_jx.
- The sign of RNE beta at very small chi (section 2).
