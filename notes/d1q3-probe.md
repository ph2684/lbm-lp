# D1Q3 probe: outcome

Registration: `notes/d1q3-probe-prereg.md` (commit ad0f6e8, pushed 2026-11-19 15:09 JST; first job 15:10:29 JST, last
15:12:57). Tables: `results/d1q3_probe.md` (`.json`); records: `results/d1q3/` (one file per condition, the tsp log);
double-precision check: `results/d1q3_dpcheck.json`. Rules applied as written. Compute: 0.12 core-h on host B (CPU, nice
19), peak RSS 191 MB per job.

## Verdicts

| result | verdict | D1Q3 | D2Q9 |
|---|---|---|---|
| R1 write-back | **same form** (P1a and P1b at 14 of 16) | κ BGK/increment 9.8–17 (BF16), 15–57 (FP16); D BGK/increment 18–59; D of 16-bit BGK 14–49 times mixed BGK; D increment/floor 0.68–1.0, mixed BGK/floor 0.80–1.23 | κ ratio 67–88; D 12.7–17.1 times mixed; floor within 9% |
| R2 walk | **different form** (P2a 0 of 20, P2b 20 of 20) | the mean flow walks as the law says (rms kΔX/law 0.90–1.37), but it is ≈ 0.5% of the phase variance: θ_rms/law 10.5–18, corr(θ, kΔX) −0.29–0.29 | θ_rms within 1.5 of the law at 37/38 and 9/10 |
| R3 correction | **different form** (P3a 10/10, P3b 0/10, P3c pass) | holds the totals (rms kΔX to ≤ 6·10⁻⁴ of uncorrected, abs ΔJ ≤ 2.1 u) but leaves θ_rms at 0.71–1.38 of uncorrected; e_m fully 16-bit / mixed, both corrected, pooled 0.976 (0.90–1.06) | θ_rms to 0.04–0.15; pooled 1.10 (1.01–1.19) |

Failed criteria, named: P1a at BF16, 2−ω = 0.05, N = 16 (κ ratio 9.8 < 10); P1b at BF16, 0.02, 16 (D/floor 0.68);
P2a at every case; P3b at every condition. P2c (slope on the exploratory arm, 0.955 ± 0.058) and P2d (N exponents of
kΔX 0.43–0.67, registered 0.5 ± 0.25) pass.

## What D1Q3 changes, and why

1. **Steepening fixes the amplitude, not the viscosity.** The sound wave's second harmonic grows as ≈ 0.09 Re_ac,
   Re_ac = U/(νk). Both viscosities of the paper work; its amplitude does not (U = 0.08 on N = 24 is Re_ac ≈ 70–190,
   a shock). A single harmonic needs Re_ac ≤ 0.2 (U ≈ 10⁻⁵–10⁻⁴). The decay rate is νk², as for the shear wave.
2. **The walk is there but small, by a factor set by Re_ac.** The phase also takes local kicks (κ_θ per step) that add
   as a martingale. The walk's share is f ≈ I d Re_ac²/κ_θ, independent of N and ν (registered estimate ≲ 1%;
   measured (θ_rms/law)⁻² ≈ 0.3–0.9%). The D2Q9 shear wave is an exact nonlinear solution, so the paper could run at
   Re_ac ~ 70 where f ≫ 1. At Re_ac = 3 (h2 up to 0.25, exploratory) the D2Q9 form returns: θ_rms/law 1.14–1.71
   (7 of 10 within 1.5), corr 0.44–0.83, slope of θ on kΔX 0.955 ± 0.058. So "the phase error is the walk" is a
   property of the Reynolds number of the wave, not of the dimension; in D1Q3 a clean single harmonic excludes it.
3. **N-scaling.** N replaces N_xN_y and s replaces 36: Var θ = (ku/(sN))² Σ D(s)(T−s+1)², θ_walk ∝ N^{3/2} at fixed
   U (D2Q9: ∝ N). Fixed U is not usable (steepening grows with N), so the runs hold Re_ac: kΔX ∝ N^{0.43–0.67}
   (predicted 0.5); θ_rms grows more slowly (N^{0.27–0.55}).
4. **Write-back is larger in D1Q3, especially in FP16**, and larger at larger N in FP16 at 2−ω ≤ 0.05 (κ ratio 15–17 at N = 16, 39–57 at the
   largest N); the mechanism
   is the same (the mixed BGK sits on the store floor, the 16-bit BGK 14–49 times above it). The increment collision of
   D1Q3 writes no mass or momentum bit for bit (−2b exact), so its D is the store floor alone.
5. **BGK's walk follows the law** (rms kΔX/law 0.77–1.15), unlike D2Q9 where BGK sits high because its kick variance
   grows along the 16-bit run. Not investigated.
6. **The correction has nothing to remove** at Re_ac = 0.2, so it does not lower the error; the equality of the fully
   16-bit and the mixed scheme with the correction (pooled 0.976) holds, also without the correction (e_m of `inc` over
   `mix` 0.79–1.30).
7. **RtN (not graded): no stagnation, a bias that grows as χ falls**, as in D2Q9. BF16 at 2−ω = 0.05: amplitude
   +0.4 ± 0.3% (N = 16), −3.6 ± 0.5% (32), −40 ± 0.5% with 1.45 times the decay rate (64, χ = 0.011); FP16 +0.06 to
   −0.68%, beyond 3 SE at N = 32 (2−ω = 0.02) and N = 64. SR stays unbiased within 2 SE.

## Not checked

N = 64 at 2−ω = 0.02 and any N above 64 (left out on a cost estimate that was 8 times too high); a mean flow U₀ ≠ 0
and the role of the mass correction; the field error and the comparison with the truncation error; the amplitude
martingale and decay-rate laws (Sec. III A); a standing wave; the correction under RtN and with FP32 sums; why BGK's
kick variance does not grow along the run; SR frequency tests specific to D1Q3 (the rounding is `lbmlp.fast`, tested
there). The local-noise estimate from κ_θ (exploratory) gives θ_rms/√(law² + loc²) = 0.52–1.3; it is not a validated law.
