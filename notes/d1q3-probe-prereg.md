# D1Q3 probe: registration

Question: do the three core results of the D2Q9 paper (v15.2, Secs. II and III B–D) appear in the same form in D1Q3?
Written, committed and pushed before any run of the design below. Script: `scripts/d1q3_probe.py`; exact-arithmetic
tests: `tests/test_d1q3_exact.py` (10 pass: exact rational arithmetic conserves mass and momentum for both collisions;
the fp64 kernel keeps them to 1e-13 over 2000 steps; the RtN kernel equals the exact operations correctly rounded, bit
for bit, in FP16, BF16 and FP32). Before this commit only two things were run: the double-precision check below, and a
smoke run at N = 8 (outside the design) to check that every arm runs and stays finite.

## Scheme

- D1Q3, c = (0, +1, −1), w = (2/3, 1/6, 1/6), c_s² = 1/3, periodic, N nodes, ν = (1/ω − 1/2)/3.
- Storage F_i = s (f_i − w_i) with **s = 6·2¹⁰ = 6144**: W_i = s w_i = (4096, 1024, 1024), powers of two, exact. The
  factor 6 makes the weights exact (as 36 does in D2Q9); the power of two is an exact change of exponent, chosen so that
  the small-amplitude wave (below) has populations of order 1, as in D2Q9, and not in the FP16 subnormal range (with
  s = 6 the populations would be ≈ 3U ≈ 10⁻⁴–10⁻⁵, at or below the FP16 normal limit 6.1·10⁻⁵).
- Every operation in fp64, rounded once (`lbmlp.fast._round`/`_radd`, the emulation of the paper's kernels; behind
  non-inlined calls). The operation order is in the docstring of `_run`, mirroring `scripts/v15_2_sqc.py`:
  - BGK: moments m = (F₀+F₁)+F₂, j = F₁−F₂, R = s+m, δρ = m/s, ρ = R/s, u = j/R, the equilibrium in Horner form,
    F* = F^eq + (σ̂F^neq − F^neq), σ̂ = fl(2−ω).
  - Increment collision (the D1Q3 increment-form MRT): the one nonconserved moment e = (−2F₀+F₁)+F₂,
    e^eq = 3(R·u²) − m, n = e − e^eq, r = σ̂n − 2n, b = r/6, F* = F + (−2b, b, b). The increment carries zero mass and
    zero momentum bit for bit (−2b is exact), so only the three final additions round the totals. In exact arithmetic
    both collisions are the same scheme (the nonequilibrium part of D1Q3 has only the e component).
  - Mixed-precision scheme: the whole step in FP32 RtN, then each population rounded once to 16 bits (SR store).
  - Correction: every step, after the step (and store), fp64 sums M = ΣF, J = Σ(F₁−F₂) per replica; defects per node
    δM, δJ from the initial totals; d_i = fl(W_i[δM + 3c_iδJ]/s) (Σ W = s, Σ W c² = s/3), rounded once, added by SR.
- Constants: σ̂ = fl(2−ω) in the 16-bit format, used by every arm of that format and by the fp64 companion; c45 = 4.5,
  1.5, 3, 6, s, W exact.

## Test wave, amplitude and the double-precision check

The only wave of D1Q3 with momentum is sound. Wave: the right-going linear sound wave started at equilibrium,
ρu = U cos kx, ρ = 1 + ρu/c_s, k = 2π/N (total mass and momentum excess zero). Its amplitude decays as e^{−νk²t}
(Chapman–Enskog for D1Q3 gives a longitudinal viscosity 2ν, i.e. the sound attenuation νk², the same rate as the shear
wave of the paper). A travelling wave keeps Σ ulp(F)² constant apart from the decay, so D(s) falls smoothly.

It steepens: the second harmonic grows with the acoustic Reynolds number Re_ac = U/(νk). Double precision, exact start,
max over t ≤ T = 1/(νk²) of |u_2k|/|u_k| and the decay rate of |u_k| over 0.2 ≤ λt ≤ 1 relative to νk²
(`results/d1q3_dpcheck.json`, N = 16–128, 2−ω = 0.1, 0.05, 0.02):

| Re_ac | max h2 (all N, 2−ω) | rate/νk² |
|---|---|---|
| 0.05 | 0.003–0.005 | 0.999–1.001 |
| 0.2 | 0.006–0.019 | 0.999–1.004 |
| 1 | 0.05–0.09 | 1.00–1.02 |
| 3 | 0.09–0.25 | 1.00–1.19 |
| 30 | 0.48–1.43 | 1.20–1.94 |

h2 ≈ 0.09 Re_ac. **The viscosities of the paper (2−ω = 0.05 and 0.02) can be used, its amplitude cannot**: the paper's
U = 0.08 on N = 24 is Re_ac ≈ 70 at 2−ω = 0.05 and ≈ 190 at 0.02, a shock within the decay time. A single harmonic
(h2 ≤ 2%, rate within 0.5%) needs Re_ac ≤ 0.2, i.e. U ≈ 10⁻⁵–10⁻⁴ here. Registered: **Re_ac = 0.2** in every
condition (U = 0.2 ν̂k), so the steepening is the same everywhere; an exploratory arm at Re_ac = 3 (h2 up to 0.25).

## Design

- Run conditions (10): {BF16, FP16} × {2−ω = 0.05: N = 16, 32, 64; 2−ω = 0.02: N = 16, 32}. N = 64 at 0.02 is
  left out for the budget (it alone would cost ≈ 0.6 core-h per format at the measured 2.5 µs per 16-bit node-step).
- Kick-only conditions (6): {BF16, FP16} × 2−ω = 0.1 × N = 16, 32, 64 (single steps only).
- T = round(1/(ν̂k²)) with ν̂ from σ̂; 20 marks over [0, T]. 32 replicas, each from SR of the exact initial
  populations (one seed per condition, the same start for every SR arm); one fp64 companion from the same start with
  the same σ̂.
- Arms: `bgk` (16-bit, SR), `inc` (16-bit, SR), `inc_corr` (+ correction), `mix` (mixed, increment collision, SR
  store), `mix_corr` (+ correction), `inc_rtn` (16-bit, RtN; replica r from the wave shifted by r/32 of a spacing,
  rounded RtN, its own companion), `inc_hi` (as `inc` at Re_ac = 3, its own start and companion; exploratory).
- Single-step kicks, at t = 0, T/3, 2T/3, T along the fp64 trajectory (state rounded RtN to the format), 256 single SR
  steps each, for `bgk`, `inc`, `mix` (increment), `mixbgk` (mixed with BGK), and `inc` at Re_ac = 3:
  D = Var(ΔJ)/u², κ = Var(Δ|c₁|/|c₁|)·N/u², κ_θ = Var(Δθ)·N/u², store floor = Σ_x Σ_{i=1,2} ulp(F_i)²/6/u².
- Recorded per mark and replica: c₁ (Fourier coefficient of u at k, from the stored F in fp64), c₂, M, J, and
  X = Σ_s J(s)/(sN), the integrated mean velocity; the same for the companion.
- Measures at T: θ̂ = arg(c₁/c₁,ref), â = |c₁|/|c₁,ref| − 1, kΔX = −k(X − X_ref) (the phase the walk predicts),
  θ_rms, e_m = (⟨θ̂²⟩ + ⟨â²⟩)^{1/2}; averages over replicas without subtracting the mean.

## The D1Q3 form of the walk law (derived before running)

The total momentum J = Σ_x(F₁ − F₂) (scaled units) is conserved in exact arithmetic; under SR each step adds a kick of
zero mean and variance u²D(s). The mean velocity is V = J/(sN) (N replaces N_xN_y, s replaces 36), the wave is
carried by it (the D1Q3 equilibrium has the exact second moment ρ/3 + ρu²; Galilean invariance fails only at O(u³)
through the third moment, negligible for |V| ~ 10⁻⁷), so a sound wave going either way is displaced by X = Σ V and
its phase is θ = −kX:

  Var θ(T) = (k u/(sN))² Σ_{s=1}^{T} D(s)(T − s + 1)²,     D(s) log-linear between the four sampled times.

With D(s) = D₀e^{−2λs} and D₀ = d N (sU)²: θ_walk = u U (I d)^{1/2} N^{3/2} / (4π² ν^{3/2}), I = (1−e^{−2})/4
(D2Q9: ∝ N, here ∝ N^{3/2} at fixed U). At fixed Re_ac (U = 2π Re_ac ν/N): θ_walk = u Re_ac (I d N/ν)^{1/2}/(2π).

What D1Q3 changes (expectation, registered): the phase also takes local kicks, of variance κ_θu²/N per step, which add
as a martingale, Var θ_loc ≈ (u²/N) Σ_s κ_θ(s) = κ_θ u² N/(4π²ν). The walk's share of the phase variance is then
f = Var_walk/Var_loc ≈ I d Re_ac²/κ_θ, independent of N and ν. In D2Q9 the shear wave allows Re_ac = U/(νk) ~ 70
(f ≫ 1, the walk dominates); in D1Q3 a single harmonic needs Re_ac ≤ 0.2, so f ≈ 0.009 d/κ_θ, with d ≈ 0.1 at the
store floor (estimated from ulp(F)² ≈ 2u²F² over the wave): **we expect the walk to be ≲ 1% of the phase variance**,
the paper's law to under-predict θ_rms, and the correction not to reduce it. At Re_ac = 3, f is 225 times larger.

## Predictions and criteria

Verdicts per result: "same form", "different form", "does not appear", by the rules below, applied as written.

**R1 Write-back** (16 kick conditions; each ratio is that of the means over the four sampled times):
- P1a: κ_bgk/κ_inc ≥ 10 and D_bgk/D_inc ≥ 5 (D2Q9: κ ratio 67–88 at ω ≥ 1.9; D of 16-bit BGK 12.7–17.1 times the
  mixed scheme's).
- P1b: D_mixbgk/floor and D_inc/floor within 0.7–1.4 (D2Q9: the floor accounts for the increment collisions within
  9%, mixed BGK falls onto it).
- Same form: P1a and P1b at ≥ 13 of 16. Does not appear: κ ratio < 2 and D ratio < 2 at ≥ 13 of 16. Otherwise
  different form (state which part).

**R2 Walk** (arms `inc` and `mix`, 10 run conditions = 20 cases):
- P2a (the paper's law as stated): θ_rms within a factor 1.5 of the law, at ≥ 16 of 20 (D2Q9: 37 of 38 on N_x = 1,
  9 of 10 on N×N). Expected to fail (θ_rms ≫ law).
- P2b (the walk itself): rms of kΔX within a factor 1.5 of the law, at ≥ 16 of 20. Expected to pass.
- P2c (advection; exploratory arm `inc_hi`): least-squares slope through the origin of θ̂ on kΔX over all replicas of
  the 10 conditions within 0.7–1.3. Reported for `inc` too, not graded.
- P2d (N): exponent of rms kΔX against N at 2−ω = 0.05 (N = 16, 32, 64), `inc` and `mix`, each format, within
  0.5 ± 0.25 (fixed Re_ac). Reported, not part of the verdict.
- Same form: P2a and P2b. Different form: P2b without P2a (the walk is there and follows the law but does not set the
  phase error). Does not appear: P2b fails.
- Exploratory, not graded: θ_rms against (Var_walk + Var_loc)^{1/2} with Var_loc from κ_θ, for `inc`, `mix`,
  `inc_hi`; the `bgk` walk.

**R3 Correction** (10 run conditions):
- P3a: the correction holds the walk: rms kΔX of `inc_corr` ≤ 0.1 of that of `inc`, at ≥ 8 of 10.
- P3b (the paper's statement that it removes the phase error): θ_rms(`inc_corr`)/θ_rms(`inc`) ≤ 0.3 at ≥ 8 of 10
  (D2Q9: 0.04–0.15). Expected to fail (ratio ≈ 1).
- P3c: pooled ratio e_m(`inc_corr`)/e_m(`mix_corr`), geometric mean over the 10 conditions, 95% bootstrap interval
  over replicas (2000 resamples, arms resampled independently), within 0.8–1.5 (D2Q9: 1.10, 1.01–1.19).
- Same form: P3a, P3b and P3c. Different form: P3a and P3c without P3b. Otherwise say which failed.

**Optional, RtN** (`inc_rtn`, reported, not graded): decay rate of |c₁| over 0.2 ≤ t/T ≤ 1 relative to the
companion (stagnation if < 0.5), mean â at T with its standard error (bias if |mean| > 3 SE). Expectation: no
stagnation, since streaming changes each population by O(c_s k) of itself per step, far above u.

## Compute

host B, CPU only, `nice -n 19`, one tsp job running the 16 conditions with at most 6 workers (4 if load > 14), each
under 1 GiB. Estimate ≈ 0.9 core-h (+ one compile). Stop and ask if it exceeds 2 core-h.
