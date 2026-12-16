# v19 registration: seed-only stability controls of the quoted N × N conditions at 2 − ω ≤ 0.020

Registered before any production run of `scripts/v19_stab.py`. The driver and the analysis (`scripts/v19_analysis.py`)
are committed with this file; the analysis was tested only on a 12 × 12 lattice that is not among the conditions.

## 1. Why

Two referees of v18 (8c94537) note that the conditions at 2 − ω = 0.010 carry the largest numbers of the paper (the
mean loss 5.4–6.2 %, the mode-error ratio 3.4–4.2, the exponents in ν) but have no stability control. At rest on
24 × 24 nodes at 0.010 every replica of both schemes diverged in v17, and so did 16 of the 32 double-precision
companions. The double-precision runs of v15.1 block E (BGK, which equals the single-rate increment collision in exact
arithmetic, from the SR-dithered BF16 state, 60–100 flow-through times) diverge at rest on 24 × 24 at 2 − ω ≤ 0.010 and
stay finite at 0.0140 and 0.0203 and with a mean flow. v14 placed the stability bound of the scheme near
U k/(2 − ω) ≈ 2. A loss measured close to that bound may be the amplification of a weakly damped mode seeded by the
rounding, not a property of the arithmetic. Block E covers 24 × 24 (every flow, 0.0203 and 0.010) and 38 × 38 (every
flow, 0.0203), but not 38 × 38 at 0.010 or 66 × 66, and it registered no criterion of growth.

## 2. Conditions (`CONDITIONS` in the driver)

Every N × N condition at 2 − ω ≤ 0.020 whose values the text, Fig. 5(b) or the cover letter quote (8c94537 and
12c65ca), as listed from the text:

| format | N | 2 − ω | flow | U | quoted in (macros of `paper/v17_numbers.tex`) |
|---|---|---|---|---|---|
| BF16 | 24, 38 | 0.0203 | rest | 0.08 | `\vtRestB` |
| BF16 | 24, 38 | 0.0203 | across | 0.08 | `\vtLossB`, `\vtRatB`, `\vtNone` (lower point), `\vtNtwoX`, `\vtEpsExp` (24), Fig. 5(b) |
| BF16 | 24 | 0.0203 | along | 0.08 | `\vtNfiveB` |
| BF16 | 24 | 0.0203 | across | 0.02 | `\vtUone` |
| BF16 | 66 | 0.0203 | rest, across | 0.08 | `\vtRestB`, `\vtLossB`, `\vtRatB`, `\vtNtwoX` |
| BF16 | 24, 38 | 0.010 | across | 0.08 | `\vtLossC`, `\vtMixFrac`, `\vtShareC`, `\vtRatC`, `\vtNone` (upper point), abstract, Conclusion, cover letter, Fig. 5(b) |
| BF16 | 24 | 0.010 | along | 0.08 | `\vtNfiveC` |
| BF16 | 38 | 0.010 | rest | 0.08 | the at-rest exponent of v17 N1 (not quoted in the text; checked as listed in the brief) |
| FP16 | 24 | 0.0203 | across | 0.08 | `\vtFpRm`, `\vtFpRf`, Fig. 5(b) |
| FP16 | 38 | 0.0203 | rest, across | 0.08 | `\vtFpL`, `\vtFpRm`, `\vtFpRf`, Fig. 5(b) |

Reference: BF16 24 × 24 at rest at 0.010, which diverged in v17. Block G (24 × 24, 0.0203, across, formats with more
significand bits than BF16) is covered by the BF16 condition, whose initial rounding is the largest.

## 3. Method

Per condition two double-precision lattices with the same rounded constants (the stored σ̂ and increment constants of
the format): the companion from the SR-rounded initial state (8 replicas; 4 on 66 × 66) and one lattice from the exact
initial state. Their difference is the rounding of the initial state alone, propagated without rounding. Increment-form
MRT with every rate ω, the correction of mass and momentum, the U and mean flow of the quoted run. E(t) is the mean over
the replicas of the energy of that difference (sum over nodes of |Δu|²) outside the wave mode (u_x at (0, ±k)) and
outside the mean (wave vector 0; a difference of the mean flow is conserved, not a growing mode), recorded every
T/20, T = 1/(νk²).

Run length: one decay time T; three where U k/(2 − ω) ≥ 1 (the conditions near the bound). The wave decays, so
U k/(2 − ω) of the flow falls in time and an instability acts first in the early part of the run; three decay times
where the start is near the bound test that no mode grows after the wave has decayed.

Cost: 1.94 core-hours at 0.8 µs per node, step and replica (block E). Run host B, CPU only, `nice -n 19`, at most
6 workers (4 if the load exceeds 14), kernels warmed in a separate step.

## 4. Criterion (per condition)

- **S1**: no replica of the companion and not the exact lattice becomes non-finite before the end of the run.
- **S2**: E(T) ≤ E(T/2): no growth over the second half of the decay time at which the values are taken.
- **S3**: E(T) ≤ E(0).
- **S4** (runs of three decay times): E(3T) ≤ E(1.5T).

Stable if S1–S4 hold. An unstable condition gives no value. If the reference is stable, the controls are void: the
result is reported as such and no condition is removed on its account.

## 5. What the outcomes do to the text

- Every quoted condition stable: the values stay. One clause in Sec. IV says that double-precision runs from the rounded
  initial state show no growing mode at the conditions quoted at 2 − ω ≤ 0.020, with a pointer to the bound.
- A condition unstable: its values leave the text, the abstract, the Conclusion, Fig. 5(b) and the cover letter, and
  the macros listed in section 2 are recomputed without it (a range loses its end; a statement that rests on it alone is
  removed). In particular:
  - BF16 24 × 24 or 38 × 38 across at 0.010: `\vtLossC`, `\vtMixFrac`, `\vtShareC`, `\vtRatC` drop that lattice; if
    both are unstable, the 0.010 values go, the abstract and Conclusion state the loss and the mode-error ratio at
    0.020 (`\vtLossB`, `\vtRatB`), and "exponents in ν" becomes the loss at the viscosities that remain.
  - BF16 66 × 66 at 0.0203: it leaves `\vtLossB`, `\vtRatB`, `\vtRestB`, and the growth with N (`\vtNtwoX`) is stated
    on 24 and 38 only.
  - BF16 24 × 24 along at 0.0203 or 0.010: `\vtNfiveB` or `\vtNfiveC` goes.
  - BF16 24 × 24 across at U = 0.02: `\vtUone` goes.
  - FP16 at 0.0203: the FP16 statements at 0.020 are restricted to the stable conditions; if none is stable, they go.
  - BF16 38 × 38 at rest at 0.010: not quoted; reported only.
- A criterion that fails is named where its result is used.

## 6. Self-test and times

- Self-test (`v19_stab.py selftest`, locally): the exact lattice has the rounded constants of the companion; the initial
  difference is non-zero and small (E = 1.9e-6 on 12 × 12); a run of 0.1 decay time returns finite records. The analysis
  was run on a 12 × 12 record (not a condition of section 2).
- Registration pushed: see `notes/registrations.md`.
