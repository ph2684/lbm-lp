# v18 registration: the Taylor–Green vortex with the present scheme, fully 16-bit against mixed precision

Registered before any production run of `scripts/v18_tgv.py`. The driver and the analysis (`scripts/v18_analysis.py`)
are committed with this file, and the analysis was committed before any production record was read. The driver's
self-test and a smoke run went first, on the run host (section 6).

## 1. Why

v17 (PR #49, frozen at f546122) restricted the claim of precision portability to FP16 at 2 − ω ≥ 0.020 and to BF16 at
2 − ω = 0.050, for a decaying shear wave. It also found that the BF16 mean loss of amplitude needs variation along x
and grows with N. The shear wave has structure along one direction only, and its nonlinear term vanishes. The
Taylor–Green vortex (TGV) has structure along both directions, and its nonlinear term does not vanish (in the
continuum it is balanced by a pressure gradient). This run tests the comparison of the two schemes there, at one
viscosity, at conditions where the flow is stable.

Records so far (no run): no TGV record has the present scheme or the mixed-precision scheme
(`side-session note v17-tgv-records.md`; `notes/tgv-crossover.md` is RtN with BGK; `notes/v13-drift-counter.md` F, S is
SR with BGK and the projected collision, without the correction). In v13 S the TGV on 38 × 38 nodes at
Re = U/(νk) ≈ 110 was destroyed by a hydrodynamic instability that the rounding seeds.

## 2. Design (`scripts/v18_tgv.py`, salt "v18")

- Flow: u = U (sin kx cos ky, −cos kx sin ky) on N × N periodic nodes, k = 2π/N, at rest (no mean flow). The TGV mode
  decays at 2νk²; one decay time is 1/(2νk²).
- Scheme as v17: increment-form MRT with every rate ω, SR, the correction of mass and momentum every step (totals in
  double precision, added by SR). Fully 16-bit ("16") and mixed precision ("mix", FP32 step and one SR store).
- Grid: FP16 and BF16 × N = 24, 38, 66 × both schemes = 12 runs, 32 replicas each, one decay time,
  2 − ω = 0.0501 (v15.1 block A, the condition of the shear-wave pool), U = 0.02.
- Each run steps three lattices: the run, its double-precision companion from the same SR-rounded initial state, and
  one double-precision lattice from the exact initial state. Companion against exact is the seed-only control: the
  rounding of the initial state alone, with no rounding afterwards.
- U = 0.02 was chosen in the smoke run (section 6). Measured as in T0 (section 4), the seed-only error outside the TGV mode grows at U = 0.08
  (× 1.2, 5.1 and 65 on N = 24, 38, 66; on 66 × 66 the vortex is destroyed) and on 66 × 66 nodes at U = 0.04 (× 1.2). At
  U = 0.02 it falls to 0.26–0.28 of its initial value at every N. The Reynolds numbers UN/ν are 112, 177 and 308 (U/(νk) = 18, 28 and 49).

**Cost.** 5.6 core-hours at 2.5 µs per node, step and replica (the smoke run went at about 2.2 µs with the third
lattice included); the largest run (66 × 66) is 1.25 core-hours. Run host B, CPU only, `nice -n 19`, at most 6 workers
(4 if the load exceeds 14). Memory: the kernels are loaded or compiled in a separate short step before the run (peak
of the smoke run 0.22 GiB over the parent and 6 workers).

## 3. Measures (per replica, after one decay time; `scripts/v18_analysis.py`)

The TGV mode is the 8 Fourier coefficients of (u_x, u_y) at the wave vectors (±k, ±k); |c| is their norm.

- â = |c|/|c_ref| − 1 against the companion; the mean loss L = −mean â in per cent, s.e. = sd/√n, resolved if
  L/s.e. ≥ 3.
- Mode error e_m = (mean |c − c_ref|²/|c_ref|²)^(1/2); field error e_f = (mean Σ|u − u_ref|²/Σ|u_ref|²)^(1/2), as in
  Eq. (R) of the paper with the TGV mode in place of the wave mode.
- out: the share of the energy of u − u_ref outside the TGV mode.
- Ratios 16/mix of e_m and e_f per (format, N), with the s.e. of their logarithm from the replica scatter; per format
  and over all stable pairs, the inverse-variance weighted geometric mean over N.

## 4. Criteria

- **T0 (stability, per run).** The seed-only field error outside the TGV mode, rms over the replicas, at one decay time
  must not exceed its value at t = 0 (G ≤ 1), no replica of the run or of the companion may become non-finite, and the
  run must reach one decay time. A pair (16 and mix at the same format and N) is stable if both runs are. An unstable
  pair gives no value and is reported as unstable, not as roundoff.
- **T1 (mode ratio, per format).** "As on the shear wave" if the geometric mean lies in [0.85, 1.4] (shear wave at
  2 − ω = 0.0501: BF16 1.14, FP16 1.05, pooled 1.10); "larger" above, "smaller" below. Predicted: as on the shear wave.
- **T2 (field ratio, per format).** "As on the shear wave" if in [1.1, 2.0] (shear wave 1.48); "larger" above,
  "smaller" below. Predicted: as on the shear wave.
- **T3 (BF16 mean loss).** "Loss" if L(16) is resolved at any stable N in BF16; otherwise "none". With a loss: whether
  L(mix) ≤ max(L(16)/2, 3 s.e.(mix)) at each such N. Predicted: none. (On the shear wave at this viscosity the BF16 loss
  is not resolved on N × N nodes; the loss needs variation along x, which the TGV has, and grows with N and as ν^−2;
  the smoke run at U = 0.02 gave +0.04 ± 0.08 % on 24 × 24 and +0.01 ± 0.09 % on 66 × 66 with 4 replicas.)
- **T4 (FP16 mean loss).** Pass if L(16) is unresolved at every stable N in FP16. Predicted: pass.
- Reported: out for both schemes, the seed-only growth G of every run, and the ratios per N.

## 5. What the outcomes do to the text

The result goes into one sentence at the end of the comparison paragraph of Sec. IV (the paragraph of the pooled
factors). It gives the ratios as macros, with N, U and the stability of the flow. The scope paragraph of the
Discussion and the precision-portability sentence of the Conclusion change as below. There is no new section, figure
or table. The abstract changes only in the rows marked so.

| outcome | Sec. IV sentence | Discussion scope | Conclusion (precision portability) | abstract |
|---|---|---|---|---|
| T1 and T2 "as on the shear wave" in both formats, T3 none, T4 pass | the two ratios per format; no mean loss resolved | "one flow" becomes the shear wave, checked on a Taylor–Green vortex at 2 − ω = 0.050 | unchanged in substance; adds that a Taylor–Green vortex at 2 − ω = 0.050 gives the same ratios | unchanged |
| T1 or T2 "larger" in a format | the ratios | the ratios carried as a limit | portability in that format restricted to the shear wave | last sentences name the TGV ratio |
| T1 or T2 "smaller" | the ratios | as in the first row | as in the first row | unchanged |
| T3 "loss" | the loss with L and the mixed-precision value | the loss carried as a limit | BF16 portability at 2 − ω = 0.050 restricted to the shear wave | last sentences name the loss |
| T4 fails | the FP16 loss | as for T3 | FP16 portability restricted to the shear wave | as for T3 |
| a pair unstable (T0) | reported as unstable at that N | – | – | – |
| no stable pair in a format | no TGV statement for that format; the instability stated | the instability carried as a limit | – | – |

A criterion that fails is named where its result is used.

## 6. Self-test, smoke run and times

- Self-test (`v18_tgv.py selftest`, locally and on the run host 2026-11-20 19:45 JST): the TGV start of the runner equals
  that of `v13_counter.Lat`; after 200 steps in double precision the runner (increment-form MRT) and `v13_counter`
  (projected collision) agree to 9.7e-16; |c| = U/√2 at t = 0; the decay rate after the start transient is 0.997 of
  2νk²; both schemes run in FP16.
- Smoke run (tsp job 166, 2026-11-20 19:45–19:53 JST, `smoke --U 0.08,0.04,0.02 --n 24,38,66`: BF16, fully 16-bit,
  4 replicas, one decay time, salt "v18s"; 0.53 core-hours estimated). Seed-only field error outside the TGV mode at
  one decay time over t = 0: U = 0.02: 0.28, 0.28, 0.26 (N = 24, 38, 66); U = 0.04: 0.56, 0.55, 1.2; U = 0.08: 1.2, 5.1, 65 (on 66 × 66 the
  vortex is destroyed). Peak memory 0.22 GiB (proportional set size over the parent and
  6 workers), with the kernels warmed in a separate step.
- Registration pushed: see `notes/registrations.md`.
