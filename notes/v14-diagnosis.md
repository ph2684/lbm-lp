# v14 diagnosis (post hoc): what grows at 2 − omega ≤ 2e-3

Not registered: diagnosis asked for after the probes of `notes/v14-highomega-prereg.md` §1, before any design of the
held stability block. Code `scripts/v14_diag.py` (A, B, `tables`), `scripts/v14_smoke2.py`; records
`results/v14_diagA.json`, `results/v14_diagB.json`, `results/v14_smoke2.txt`, `results/v14hw_repcheck.jsonl`; tables
`results/v14_diag_tables.md`. Flow throughout: the decaying shear wave (unforced Kolmogorov-type flow) u_x = U sin(k y)
with k = 2π/N_y (the fundamental of the lattice), D2Q9, populations stored as 36 (f − w). Perturbation wavenumbers are
given as (k_x, k_y) in units of 2π/N_x and 2π/N_y. Collisions: BGK (std/bgk), increment-form MRT with all non-conserved
rates equal to omega (irb/bgk, the same scheme as BGK in exact arithmetic), TRT at Lambda = 1/4 (std/l4).

## A. fp64 alone on N_x × N_y = N × N: what grows

Seeded by the BF16 dither (relative energy 1e-6), BGK (table A of `v14_diag_tables.md`):

| N_x × N_y | k | U | 2 − omega | growth per step | per T_a = N/U | / (U k) | growing part |
|---|---|---|---|---|---|---|---|
| 24 × 24 | 2π/24 | 0.08 | 2e-3 | 0.026 | 7.9 | 1.26 | (±1, 12), side bands (±1, ±10) |
| 24 × 24 | 2π/24 | 0.08 | 2e-4 | 0.030 | 8.9 | 1.41 | (±1, 12), (±1, ±10) |
| 24 × 24 | 2π/24 | 0.08 | 2e-6 | 0.031 | 9.2 | 1.47 | (±1, 12), (±1, ±10) |
| 48 × 48 | 2π/48 | 0.08 | 2e-4 | 0.015 | 8.9 | 1.41 | (±1, 24), (±1, ±22) |
| 24 × 24 | 2π/24 | 0.02 | 2e-4 | 0.0071 | 8.5 | 1.36 | (±1, 12), (±1, ±10) |

(growth from the crossings of E2D/Esig = 1e-4 and 1e-2, E2D the energy in modes with k_x ≠ 0; resolution ≈ 2 %.)

The growing part has k_x = 1 (the longest wave along the flow) and k_y = N_y/2 (the Nyquist wavenumber across it): a
y-checkerboard modulated once along x. It sits in the non-conserved moments (non-equilibrium e, eps, p_xx, p_xy carry
0.21–0.30 of its energy each; the velocity hardly any). Its growth per step is 1.3–1.5 U k_x, the same from 2 − omega =
2e-3 to 2e-6, so about 9 e-folds per flow-through time independent of N, U and 2 − omega. It is neither of the two
candidates as stated: not a physical shear instability (that would be in the velocity at low k_y, and the sinusoidal
profile with the fundamental k_x = k on a square is not unstable), and not a high-wavenumber mode growing at a rate
independent of N; it is a non-hydrodynamic (ghost) mode at the Nyquist k_y, carried along x by the local velocity
U sin(k y), whose growth is set by U k_x. On N_x = 1 no mode has k_x ≠ 0, which is why 1 × N_y is stable in fp64 (the
second half of the hypothesis holds). The boundary (table A' of `v14_diag_tables.md`, all fp64 BGK records of
`results/v14hw_stab.jsonl.gz`): stable for U k / (2 − omega) ≤ 1.96, unstable for ≥ 2.62, across U = 0.01–0.08, N =
16–48 and 2 − omega = 2e-2, 2e-3; i.e. the shear wave on a periodic N × N lattice is unstable once U·2π/N_x ≳ 2.3
(2 − omega). (For U = 0.1 and 2 − omega = 2e-6 that is every N_x below about 1e5.)

TRT at Lambda = 1/4 (24 × 24, U = 0.08, 2 − omega = 2e-4, BF16 constants, so omega_- = 0 exactly) grows in a different
mode: (±1, 0), carried by the odd non-conserved moments q_x, q_y (0.92 of the energy), at 0.0079 per step = 0.38 U k.
These are the moments whose relaxation fl(omega) = 2 switches off.

## B. 16-bit on N_x × N_y = 1 × 24 (U = 0.08, k = 2π/24), where fp64 is stable: what grows

Variance per node of the difference (16-bit run minus its fp64 companion) by moment, conserved moments as they are,
non-conserved ones as non-equilibrium parts (tables B, B' of `v14_diag_tables.md`, BGK unless stated, 8 replicas):

- The growth is in the non-equilibrium parts of the non-conserved moments eps and e (then p_xx), at k_y = 12 =
  N_y/2: the same Nyquist ghost as in A, here without any k_x. The shear velocity j_x accumulates roughly linearly at
  first (independent kicks, undamped at this viscosity) but it is not what blows up.
- The white-noise level of the question, q (1 − (1 − (2 − omega))^(2t)) / (1 − (1 − (2 − omega))^2) with q the
  one-step variance (q t where RtN runs at omega = 2 exactly), holds in one case only: FP16, SR, 2e-3, where eps sits at
  2.2 times it at 4 T_a and saturates (log-slope 0.1 between 2 and 8 T_a). Everywhere else it is exceeded: 9–25 times
  at 4 T_a, with log-slopes d ln Var / d ln t of 1.4–2.3 over 1–2 T_a, 2–4 over 2–12 T_a, and then (BF16) explosive
  (10–11 between 8 and 12 T_a) up to the first non-finite value at 12–35 T_a. FP16 at 2e-4 and 2e-6 follows the same
  slopes (2–3.7) but from a level 64 times lower in absolute terms (eps_u² units are comparable across formats) and is
  still finite at 40 T_a; at 2e-4 it flattens after 20 T_a (slope 0.4).
- The growth rate per step in the steep phase is 1–4e-3 in both formats (rate / eps_u ≈ 0.3–1 for BF16, ≈ 2.5 for FP16):
  it does not scale with the unit roundoff, so it is not a multiplicative rounding effect of size eps_u per step.
- At 2e-3, BF16 grows past the white-noise level (15 times at 4 T_a) and then fluctuates at a high level (negative
  slopes after 12 T_a, 8/8 replicas finite at 40 T_a under SR; under RtN 4/8 non-finite by 30 T_a), whereas FP16
  saturates near the prediction: whether the relaxation 2 − omega or the growth wins depends on the format.
- irb (2e-4, BF16, SR) behaves as BGK (slopes 1.4–4.8, non-finite by 24 T_a); TRT at Lambda = 1/4 explodes within
  1–3.5 T_a (its odd rate is zero).

So the predicted amplification 1/sqrt(2 (2 − omega)) of independent kicks is not what happens, except where 2 − omega is
large against the growth (FP16, 2e-3). The difference grows faster than independent kicks would allow (variance ∝ t^2
to t^4 before the blow-up), i.e. the rounding errors that feed the Nyquist ghost are correlated from step to step, or
the ghost is forced by a quantity that itself accumulates (the non-equilibrium eps responds to changes of its
equilibrium, which depends on u², and u accumulates noise). Which of the two is not established.

## What depends on the arithmetic (as far as the existing records tell)

| behaviour | depends on format / rounding / P? | evidence |
|---|---|---|
| growth of the k_x = 1, k_y = N_y/2 ghost on N × N (fp64 boundary U k ≈ 2.3 (2 − omega), ≈ 9 e-folds per T_a) | **no** for its existence: fp64 has it, and FP32 from the same dithered start is identical to fp64; the 16-bit arms reach it sooner (12 × 12, 2e-4: SR and RtN first non-finite at 2.3 T_a, P-RtN and P-SR at 3.1–3.2, while the companion's E2D/Esig is still 2e-5 at 4 T_a), i.e. per-step rounding seeds more than the dither; growth rates of the 16-bit arms not measured | A; `v14hw_stab.jsonl.gz`; smoke2 |
| seeding of that mode | **yes**: from an x-invariant start RtN, FP32 and P-RtN keep E2D = 0 exactly (deterministic rounding of an x-invariant state is x-invariant) and never seed it; SR and P-SR seed it during the run (first non-finite at 2.2 and 3.1 T_a on 12 × 12, the same as from the dithered start) | smoke2 |
| RZ | **yes**: RZ damps every mode including the growing one (E2D falls to 1e-14 on 12 × 12 at 2e-4 while the companion blows up), and the wave with it (1 × 24, FP16, 2e-4: amplitude −40 % in 5 T_a) | smoke2 |
| blow-up on 1 × N_y | **yes, round-off proper**: fp64 stable; BF16 blows up after 12–35 T_a at 2e-4 and 2e-6 (SR and RtN; irb too); FP16 grows by the same exponents from a 64-times lower level and is finite at 40 T_a; at 2e-3 FP16 saturates at the white-noise level while BF16 does not | B, B' |
| RtN loses sigma n (omega = 2 exactly) | yes, by format and 2 − omega: lost fraction 1.0 at every 2 − omega ≤ 2e-3 in BF16 and ≤ 2e-4 in FP16, 0.03 at FP16 2e-3, 0 at 2e-2; SR keeps it in expectation (std relaxation: 0.98–1.06 wherever the sampling error is ≤ 0.06; at 2e-5 and 2e-6, where FP16 sigma is subnormal, 0.60–1.36 with errors 0.06–0.36, not resolved by 64 draws) | `v14hw_repcheck.jsonl` |
| BGK write-back penalty under P | P with SR store: single-step D of BGK 0.88–0.98 of the store floor (24 × 24, U = 0.08, 2e-2), against 13–16 times for 16-bit BGK | smoke2 |
| TRT at Lambda = 1/4 | its odd rate fl(omega) = 2 is a representation effect (BF16 ≤ 2e-3, FP16 ≤ 2e-4); the growth of the (±1, 0) q-mode appears in fp64 with those rounded constants | A, `v14hw_consts.jsonl` |

Reading: the instability of the scheme on N × N lattices is a property of BGK at 2 − omega ≲ U k / 2.3, not of the
arithmetic; what the arithmetic decides is whether and how fast it is seeded (deterministic rounding cannot seed it from
an x-invariant state, SR can) and whether RZ's bias suppresses it. On 1 × N_y the blow-up is a round-off effect, and its
timing depends on the format.
