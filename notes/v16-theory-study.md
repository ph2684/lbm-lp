> Copied unchanged from the orchestrator's side-session notes (minimal-setting-theory.md, 2026-11-19); corrections are in notes/v16-stage1.md.

# What theory the paper would develop in a minimal setting (study, 2026-11-19)

Read-only study for the orchestrator. Sources: `paper/main.tex` (not in this public snapshot) and `paper/v15.2-claims.md` (not in this public snapshot) on
`origin/claude/v15-2-revision-655b7d`; `v15.2-literature.md`, `roundoff-ou-lit.md`,
`roundoff-conservation-prior-art.md` in this folder; Croci and Giles arXiv 2010.16225v2 (HTML, read
through Sec. 4.1 by a fetch agent; the SR theorem statements 4.3–4.4 only from a summary).
No simulation was run. Scripts (scratchpad, seconds of numpy): linear D1Q3 eigenvalues, the D2Q9→D1Q3
grouping identity, store-floor constants.

Labels: **[V]** verified here numerically or exactly; **[D]** derived by hand, not verified;
**[C]** conjecture; **[L]** from literature.

---

## 0. The one structural fact that changes the question

**[V] D2Q9 on a line of nodes (1×N, fields depending on y only) is, in exact arithmetic, two coupled
D1Q3 lattices.** Group the nine populations by c_y ∈ {0, ±1}:

- the sums over c_x, g_{c_y} = Σ_{c_x} f_i, have the D1Q3 weights (2/3, 1/6, 1/6) and exactly the D1Q3
  isothermal equilibrium in (ρ, u_y); the u_x terms cancel identically. This is a **D1Q3 fluid**
  (mass, momentum j_y, sound along y);
- the first c_x-moments, h_{c_y} = Σ_{c_x} c_x f_i, have the equilibrium w̃_{c_y} j_x (1 + 3 c_y u_y):
  exactly the **D1Q3 advection–diffusion equilibrium of the scalar j_x, advected by u_y**, the
  velocity of the first lattice;
- the third group (c_x² moments) is slaved and nonconserved.

Checked numerically to machine precision for random (ρ, u_x, u_y). With BGK, or any collision with a
single rate, the groups do not mix in exact arithmetic. The shear wave is a scalar wave of j_x on the
second lattice, with the first lattice at rest. Corollaries:

- **[V]** The linear decay of D1Q3 advection–diffusion with BGK is νk²[1 + k²(1/12 − σ²/3)], with
  ν = (1/3)(1/ω − 1/2) and σ = 1/ω − 1/2. That is the D2Q9 shear-wave formula of the literature note,
  hence e_tr = k²/12 near ω = 2 in both (eigenvalues at N = 32 and 128, ω = 1 to 1.98).
- The walk of the manuscript is the walk of the **total momentum of the D1Q3 fluid**. The displacement
  is the **advection of the scalar by the fluid's mean velocity**. The mass lag is V = J_y/M of the fluid.
- **[V/D] At rest the fluid lattice stores zeros. Its walk is fed only because rounding acts on the
  individual D2Q9 populations, whose values (±3W u_x) belong to the scalar wave.** Rounding couples the
  groups that exact arithmetic separates. A stand-alone D1Q3 fluid at rest, stored as deviations,
  would hold zeros exactly and would not walk.

So the minimal carrier of everything in Secs. III A–D of the manuscript is not "D1Q3" but **a D1Q3
scalar advected by a D1Q3 fluid, sharing storage**. D2Q9 on a line is exactly that, and the manuscript
already establishes its laws there (N_x = 1).

---

## 1. Sorting the claims

(a) needs only a kinetic scheme with conserved moments (any d, one conserved moment is enough);
(b) needs two velocity components on a line (an advecting velocity that is itself a conserved total,
plus the rounding coupling of §0); (c) needs a lattice extended in two dimensions.

| claim / item (v15.2) | class | remark |
|---|---|---|
| Write-back identity j* = j + ω[j(F̂eq) − j]; BGK writes ω×defect, increment forms nothing | (a) | the algebra holds for any conserved moment; in D1Q3-AD it writes into the mass |
| Moment-space collision writes back with weight 1; TRT writes ω_−×momentum, ω×mass defect | (a) | in a D1Q3 fluid the odd nonequilibrium part is identically zero, so TRT = BGK there in exact arithmetic |
| Store floor Σ ulp²/6 as the variance after an increment; the TRT sub-floor (Sterbenz) | (a) | the floor constants follow in closed form (§3.2) |
| Martingale of the amplitude, Var β = (3/2)κε/(Nχ), the 1/χ factor | (a) | the C–G part; N → number of nodes N^d |
| RtN stagnation on N_x = 1, thresholds χ* by collision | (a) | D1Q3-AD is the D2Q9 j_x group; the rest population is C–G's slow variable |
| **unexplained:** RtN stagnation with TRT on N_x = 1 (claims §5) | (a) | 3-population deterministic map; could be analysed exhaustively in D1Q3-AD |
| Walk of the totals under SR (the random walk of the k = 0 mode) | (a) | the zero mode that C–G's Dirichlet setting excludes (§3.1) |
| Displacement X = ΣV, Var θ ∝ t³, Eq. (walk), per-replica θ = k∫V, linear-equilibrium test | (b) | needs a conserved advecting velocity and the quadratic equilibrium |
| The walk at rest fed by the wave's own populations | (b) | the rounding coupling of §0 |
| Mass lag with a cross-flow, Eq. (mass); the mass term added after the first comparison | (b) | the M3/M4 edge failures sit here |
| Correction restores the totals; pairwise FP32 sums; subnormal increments | (a) | sum capacity depends on N^d, the number of terms |
| O(U0y²) viscosity defect with a cross-flow that does not fall with N | (a)/(b) | **[D]** the known D1Q3 advection–diffusion defect: an equilibrium linear in the advecting velocity gives D_eff = (c_s² − V²)(1/ω − 1/2), relative −3V² (−1.9 % at V = 0.08); worth checking against `\vwDefect` |
| e_tr = k²/12 and the equilibrium-start transient | (a) | identical in D1Q3-AD [V] |
| Mixed-precision attribution (store vs arithmetic) | (a) | |
| RtN bias ∝ N² at rest and with a flow; ratio ~ε² between formats | (a) **[C]** | a per-node bias does not average over nodes; it accumulates over ∝N²/ν steps (§3.6) |
| Walk averages as N_x^{−1/2} | (c) | |
| Residual roundoff "does not fall with N" (p ≈ 0) | general law, **value (c)** | d = 2 is marginal: N^{1−d/2} (§3.5) |
| Crossover N* = 27/77 against e_tr | (c) for the value | **[D]** follows from the floor without fitting (§3.5) |
| Field error, its 1.45 ratio, "noise outside the wave mode and the totals" | (c) | x-dependent modes |
| **weak:** mean amplitude loss (second order; N^0.8 with a wide CI; unresolved across the wave; K depends on ν) | (c), maybe partly (b) **[C]** | needs nonlinear interaction of field noise with the wave |
| **weak:** equality withdrawn at three conditions; pooled ratio 1.10 (RE 1.01–1.19) | (c) | |
| Stability bound Uk/(2−ω) ≲ 2; instability with 2–4 wavelengths (Kolmogorov) | (c) | conditions that exist only because of the N×N box |
| RtN "nodes round differently" on N×N | (b)/(c) **[C]** | the RtN-rounded run "stays uniform along x", i.e. it is a line run; the distinction looks unnecessary |

**Three lines:** (a) holds the mechanisms: write-back, store floor, martingale with 1/χ, RtN stagnation,
walk of the totals, correction, truncation, probably the RtN bias. (b) holds the advective feedback:
displacement law, mass lag, and the walk fed at rest. (c) holds averaging over x, the field error, the
mean loss, the pooled comparison ratios, the stability limits, and the values (not the law) of the
residual floor and the crossover. **Most open or weak items of the claims file sit in (c).** Only the
TRT-RtN stagnation sits in (a).

---

## 2. Candidate minimal settings

| setting | mechanisms present | closed form | cannot show |
|---|---|---|---|
| **D1Q3 advection–diffusion, one conserved moment** (C–G's LBM twin; ≡ the D2Q9 j_x group with a fixed cross-flow) | C–G stagnation (rest population); SR martingale and 1/χ; write-back into the mass; store floor; increment form; walk of the total mass (harmless to the wave: it shifts the k = 0 mode only); correction; e_tr = k²/12 exactly as for D2Q9 | everything linear: the 3×3 one-step operator, κ, D_M, Var β, the drift of the mean, e_tr; RtN as a finite map | **the advective feedback** (V is a parameter, not a total), the mass lag, the mean loss. The paper's main new mechanism is absent. Caution: rounded constants fl(1 ± 3V) make Σ W_i â_i ≠ 6, a deterministic mass drift with BGK at V ≠ 0 [D] |
| **D1Q3 fluid (mass + momentum), sound wave** | write-back into momentum and mass; walk of J and M; Doppler displacement (needs the quadratic equilibrium); mass lag; correction of both | the walk law with d = 6γ (standing wave); κ for the two sound modes | **[D] no exact solution at the manuscript's Reynolds numbers.** The nonlinear steepening time 1/(kU) against the decay time N²/(4π²ν) gives a ratio Re/(2π); at Re ~ 10²–10³ the wave steepens into a shock before it decays. The isothermal D1Q3 lacks Galilean invariance at O(u³). No population has a second-order collision increment, so the C–G stagnation mechanism is unclear [C]. TRT = BGK; the collision classes collapse |
| **D2Q9 on a line (1×N), shear wave** = scalar D1Q3 advected by fluid D1Q3 (§0) | all of (a) and (b); exact nonlinear solution (advection vanishes except through the mean u_y); the walk fed at rest | κ_floor = 3γ/8 and d = 18γ reproduce the measured 0.13–0.17 and 5.8–6.6 [V]; walk law; mass lag; residual ∝ N^{1/2} | x-dependent modes: averaging, field error, mean loss (partly), the 2D marginality |
| **N×N** (present) | all | the same laws, plus N_x averaging | – (but it brings the conditions of the (c) rows) |

**Verdict of §2:** D1Q3-AD is the right *bridge* to C–G, but it cannot carry the paper. A D1Q3 fluid
can carry the feedback only at low Re, without an exact solution, and loses the collision story. The
line is the minimal carrier of the paper's mechanisms.

---

## 3. The theory, as generally as it honestly goes

Setting: a kinetic scheme on a periodic lattice of N^d nodes. Its moments m_a = Σ_i φ_a(c_i) f_i are
conserved in exact arithmetic. It stores the f_i (as deviations, scaled by s: s = 6 in D1Q3, 36 in D2Q9).
SR adds each step a perturbation ε of zero mean, mean independent of the past [L: Connolly et al.;
C–G Lemma 2.1/4.1]. ε_r = unit roundoff.

### 3.1 Projection of the per-step noise (three classes of modes)

Linearize the one-step map L(k) for each Fourier mode. Its eigenvalues are kinetic (|μ| ≈ |1 − ω|),
hydrodynamic with k ≠ 0 (|μ| ≈ 1 − νk²), and, at k = 0, exactly 1 for each conserved moment.

1. **Kinetic modes:** stationary variance q/(1 − (1 − ω)²) = q/[ω(2 − ω)]. This is the algebra of
   fluctuating LBM [L: Adhikari et al. 2005 Eq. 9; Dünweg et al. 2007] and of roundoff noise in
   recursive filters [L, not read: Jackson 1970]. Near ω = 2 the nonconserved moments store noise
   enhanced by 1/(2 − ω).
2. **Hydrodynamic modes, k ≠ 0:** the noise accumulates as a martingale until the mode decays. The
   variance of the relative amplitude after one decay time is ≈ q/λ, with λ = νk². This is C–G's
   Σ_k 1/(1 − |S(s_k)|) [L, Thm 4.2]. **[D]**
3. **k = 0, the conserved totals:** 1/(1 − |μ|) = ∞. The totals walk without bound, Var = D ε_r² t.
   **C–G work with Dirichlet data, whose mode sum starts at k = 1 [L, their Eq. 10], so this class is
   absent there.** In a periodic or Neumann parabolic problem under SR the mean would walk in the same
   way. **[D]**

### 3.2 The store floor is a closed-form quantity

SR of a value at a uniformly random position within the spacing has variance ulp²/6. For values spread
over a binade, ⟨ulp²⟩/6 = γ ε_r² x² with **γ = 1/(4 ln 2) = 0.361** [V].
- D2Q9 line, shear wave: D = Σ c_iy² ulp²/6 ≈ 18γ N U² ε_r², i.e. d = 18γ = 6.5; κ_floor = 3γ/8 = 0.135.
  Exact ulp at U = 0.08 gives d = 6.25 and κ = 0.129 **[V]**, against the measured d = 6.3–6.6 and
  κ = 0.13–0.17.
  The binade position of U moves them by up to ±35 % (U = 0.02: 4.6, 0.086; U = 0.05: 7.8, 0.170) [V].
  This probably explains the irregular U-scatter noted in `chi-second-variable.md` [C].
- Over one decay time the amplitude falls by 1.44 binades, so time-averaged constants approach the
  binade average. **[D]**

### 3.3 Write-back (why rebuilding the equilibrium fails and an increment does not)

For any collision f* = f^eq(m̂) + (1 − ω)(f − f^eq(m̂)), the conserved moments after the collision are
m* = m + ω[m(f̂^eq) − m]. This is exact algebra once the operations after f̂^eq are exact. In exact
arithmetic m(f^eq(m)) = m by construction. Rebuilt from rounded moments through rounded operations,
the defect δ = m(f̂^eq) − m = O(ε_r |m|) per node has, under SR, zero mean and variance γε_r² Σ_ops
(∂m/∂op · value)². It enters the conserved moment with weight ω. An increment form f* = f + Δ̂ with
Σ φ_a Δ = 0 leaves only m(Δ̂) = O(ε_r |Δ|), and |Δ| ~ ω|f^neq| ≪ |f|. Its final addition fl(f + Δ̂)
is the store floor. **[D]** Hence D_BGK = D_floor + ω² D_def, with D_def independent of ω at fixed state.

Rough operation count, **not verified** (first-order propagation, γ per rounding):
- D1Q3 fluid, standing sound wave: D_def/D_floor ≈ 7.
- D1Q3-AD: D_def/D_floor ≈ 6.
- So D_BGK/D_inc ≈ 25–30 at ω ≈ 1.95. The manuscript's D2Q9 value is 13–17, the same order.

### 3.4 Feedback through advection (needs (b))

If the advecting velocity is a ratio of conserved totals, V = J/M, the walk of the k = 0 totals moves
the whole solution: X(t) = Σ_s V(s), Var θ = (kε_r/(sN^d))² Σ_s D(s)(t − s + 1)². That is t³ while D
is constant [L: Brouwer 1937, not read]. With D(s) ∝ e^{−2λs} and t = 1/λ,
Var θ = (kε_r/(sN^d))² I D(0)/λ³, with I = (1 − e^{−2})/4 = 0.216.

In a linear problem (heat equation; advection–diffusion with a given V) the k = 0 walk only adds a
constant and does not reach the k ≠ 0 modes. **The feedback is the nonlinear (Galilean) part of the
equilibrium acting on a conserved total.** With J held, a mass walk changes V by −V(M − M0)/(sN^d):
the mass lag, present only with a mean flow. **[D]**

General scaling for a wave along one axis of a d-dimensional cube, D(0) = d N^d U²:

  θ_rms(1/λ) = ε_r U (I d)^{1/2} N^{2 − d/2} / (s (2π)² ν^{3/2}). **[D]**

This gives d = 2, s = 36: the manuscript's Eq. (sq) exactly [checked algebraically]. For d = 1, s = 6:
ε_r (UN/ν)(I d N/ν)^{1/2}/(24π²), which grows as N^{3/2}.

### 3.5 What the correction does, and what remains

Restoring the k = 0 totals each step removes class 3. **The periodic scheme returns to the situation of
C–G: every retained error lies in modes that the scheme itself damps.** What remains in the wave mode
is class 2:

  e_m ≈ ε_r [κ N^{2−d}/(4π²ν)]^{1/2}, with κ in units of ε_r²/N^d.

So e_m ∝ N^{1/2} in d = 1, N^0 in d = 2 (marginal), N^{−1/2} in d = 3. **[D]** This is the dimension
dependence of C–G's SR bounds (1D ε Δt^{−1/4} = ε K^{1/2}; 2D ε·log; 3D ε [L, Table 2]). **The
manuscript's "floor that barely changes with N" is the 2D marginal case, not a property of the LBM.**

Crossover with e_tr = π²/(3N²) in d = 2: N* = [π²ν^{1/2}·2π/(3√κ ε_r)]^{1/2} ∝ ε_r^{−1/2}.
- κ = 0.13 and ν = 0.00427 (2 − ω = 0.05) give N* ≈ 31 (BF16) and 88 (FP16), against the measured 27
  and 77. The ratio is √8 = 2.83 against 2.85 measured. **[D, no fitted parameter]**
- e_m also contains the phase scatter, so the predicted N* is expected a little high.

The field error sums class 2 over all modes: ∝ (ε_r²/ν) Σ_k N^{−d}/k². That is log N in 2D, plus the
kinetic modes of class 1 with 1/[ω(2 − ω)]. **[C]** The measured exponent of N is about 0.

### 3.6 Round-to-nearest

- **Stagnation [L + D]:** C–G's criterion, fl(x + δ) = x for |δ| ≤ (ε_r/2)|x|, applies to populations
  whose collision increment is second order in Kn: the rest population of D1Q3-AD; in the D2Q9 shear
  wave, the populations with c_y = 0. Their increment per step is ≈ λ|F|, so they freeze when
  χ = νk²/ε_r ≲ 1/2–1 (by binade position). Why the threshold depends on the collision (BGK 0.4–1.6,
  projected 0.15–0.2) is **not derived** here. The 3-population RtN map of D1Q3-AD is small enough to
  analyse exhaustively; that, and the TRT case, would be a gain of the minimal setting.
- **Bias [C]:** a deterministic per-node rounding error does not average over nodes, unlike SR
  (∝ N^{−d/2}). It accumulates linearly over the ∝ N²/ν steps of a decay time. The relative loss
  should therefore be ∝ ε_r² N²/ν in any d. The ε_r² is suggested by the measured BF16/FP16 ratio of
  ≥ 50 against 64. Hence RtN against SR scales as N² against N^{1−d/2}, and gets worse under refinement
  in every dimension. Its microscopic origin (why second order) is not derived.

### 3.7 Assumptions (what SR gives, what fails under RtN)

SR: zero mean and mean independence. These make the variances add, give the martingale, and give the
walk. The γ model assumes values spread over a binade; it fails near subnormals and for a value pinned
at a fixed binade position (e.g. the "3 + small" in the equilibrium polynomial). Linear propagation is
assumed for all of 3.1–3.5. RtN breaks independence and zero mean, so none of the variance laws apply.
Stagnation and bias replace them.

---

## 4. Explicit predictions for the D1Q3 probe

Conventions: c ∈ {0, ±1}, w = (2/3, 1/6, 1/6), F_i = 6(f_i − w_i ρ0), W = (4, 1, 1) (powers of two),
ν = (1/3)(1/ω − 1/2), k = 2π/N, χ = νk²/ε_r, γ = 0.361, I = 0.216, λ = νk². Totals in stored units:
M = Σ F_i and J = Σ c_i F_i.

| # | quantity | prediction | status |
|---|---|---|---|
| P1 | AD, BGK, exact arithmetic: decay rate | νk²[1 + k²(1/12 − σ²/3)], σ = 1/ω − 1/2 → e_tr = k²/12 near ω = 2 (same as the D2Q9 shear wave) | [V] |
| P1′ | fluid, standing sound wave | amplitude decay νk² (k² correction ≈ 0 near ω = 2, 0.083k² at ω = 1); frequency c_s k | [V] |
| P2 | AD, SR, increment collision, store floor, C = A sin kx at V = 0: per-step variance of M | D_M = 9γ N A² ε_r² ≈ 3.25 N A² ε_r² (2.15–3.94 by binade position of A) | [V] (constant) / [D] (that the floor is all) |
| P3 | AD, same: κ (variance of the relative amplitude per step, in ε_r²/N) | 3γ/4 = 0.27 (0.16–0.35 by binade); Var β = (3/2) κ ε_r/(N χ) | [V] constant / [D] law |
| P4 | AD, same: rms of the relative wave-amplitude error after one decay time | ε_r [κN/(4π²ν)]^{1/2}, **∝ N^{1/2}** (against N^0 on N×N) | [D] |
| P5 | AD, drift of the mean C̄ = M/(6N) relative to A | rms = ε_r (γt/(4N))^{1/2}; at t = 1/λ: ε_r (γN/ν)^{1/2}/(4π); grows as √t without bound; the **phase of the wave is unaffected** (no feedback); restoring M removes the drift | [D] |
| P6 | BGK vs increment, single SR step | D_BGK = D_floor + ω² D_def, linear in ω²; increment flat in ω; D_BGK/D_inc of order 10–30 at ω ≈ 1.95 | form [D], constant rough |
| P7 | fluid, SR, standing sound wave, increment, no correction: per-step variance of J, M | D_J = 6γ N U² ≈ 2.2 N U² (1.9–2.3); D_M ≈ 18γ N U² ≈ 6.5 N U² (traveling wave: D_J = 12γ N U²) | [V] constants / [D] floor |
| P8 | fluid, same: phase error after one decay time | θ_rms = ε_r (UN/ν)(I d N/ν)^{1/2}/(24π²), d = D_J(0)/(NU²); **∝ N^{3/2}**; per replica θ = k ΣV; with the linear equilibrium V walks but θ ≈ 0; holding J reduces θ to the P4 level; with a mean flow U0, holding J alone leaves θ = −kU0 Σ(M − M0)/(6N) | [D] |
| P9 | validity of P8 | requires Re/(2π) = UN/(2πν) ≲ 1, or the sound wave steepens before it decays | [D] |
| P10 | RtN, AD, BGK | stagnation for χ below O(1/2–1), comparable to the D2Q9 line (BGK 0.4–1.6) | [C] |
| P11 | RtN, increment, no stagnation | relative amplitude loss per decay time ∝ ε_r² N²/ν; BF16/FP16 ≈ 64 | [C] |

The cleanest discriminating tests:
- P4 against the N×N result: the N exponent should be ½, not 0.
- P5: the mass walks but the phase does not, in AD.
- P8 at low Re: the walk feeds the phase only with momentum and a quadratic equilibrium.

---

## 5. New against known, in the minimal setting

**Known [L]:**
- RtN stagnation and SR martingales for the heat equation in 1–3D, including the dimension
  dependence (C–G).
- Noise projected on nonconserved moments with factor ω(2 − ω) (fluctuating LBM; physical noise,
  not roundoff).
- Roundoff in recursive filters (DSP).
- Integrated random walk t^{3/2} (Brouwer).
- Roundoff breaks exact conservation in the LBM (Boghosian et al. 1997).
- Restoring totals every step (GROMACS manual; Sanjeevi et al. 2018 for mass at walls).
- Compensated time stepping holds the mass of a 16-bit model (Klöwer et al. 2022).
- Shifted storage (Skordos; Gray & Boek; Lehmann et al.).
- The D1Q3 advection–diffusion V² defect is textbook-level [I did not locate the citation].
- Whether the D2Q9-line → two-D1Q3 decomposition is in print: **not searched**. It is elementary;
  Ginzburg's D1Q3 reductions may contain it.

**New (none found in the prior-art notes):**
1. Under SR the conserved totals of a periodic scheme walk. This is the mode C–G's Dirichlet analysis
   excludes.
2. Through the Galilean part of the equilibrium, the walk of a conserved velocity displaces the whole
   solution as t³.
3. The rebuilt equilibrium writes ω × its rounding defect into the conserved moments; increment forms
   do not.
4. Restoring the totals returns the scheme to the C–G situation.
5. The residual then follows C–G's dimension dependence (2D marginal), which predicts N* ∝ ε_r^{−1/2}
   without fitting.
6. In D2Q9 the walk at rest is fed through shared storage by another group's populations.

**Relation to C–G in the minimal setting:** cleaner in form, weaker in novelty if D1Q3-AD alone. A
D1Q3-AD paper would read as "C–G for the LBM in 1D, plus a zero mode", and its only new mechanism
would be write-back. The relation becomes **both cleaner and stronger** if the theory is stated
generally (§3), with D1Q3-AD as the explicit bridge and the line as the carrier. Then three of the
paper's results become statements about C–G's mode sum:
- what C–G exclude (k = 0);
- what nonlinearity does with it (feedback);
- what the correction restores (C–G's case, with their d-dependence).

---

## 6. Outline of a rewritten paper (half a page)

1. **Introduction:** C–G; the two LBM structures (conserved moments that the collision rebuilds; a
   conserved advecting velocity); question; result in one paragraph.
2. **Scheme and rounding:** D2Q9 on a line, read as a D1Q3 scalar advected by a D1Q3 fluid (one
   paragraph and one equation); shifted storage; SR/RtN; the mixed-precision scheme; companion.
3. **Theory:** (i) the three classes of modes (kinetic, hydrodynamic k ≠ 0, k = 0); (ii) store floor in
   closed form (γ); (iii) write-back identity; (iv) walk and advective feedback (t³ law); (v) correction
   → C–G; residual ∝ N^{1−d/2}, N*.
4. **Results on the line:** single-step κ and D against the closed form (no sampling needed for the
   floor); the BGK excess ∝ ω²; walk law and its interventions; mass lag; correction; martingale and
   1/χ; RtN stagnation (D1Q3-AD as the C–G twin) and bias.
5. **Confirmation on N×N:** N_x^{−1/2} averaging; residual N-exponent 0 (d = 2) against ½ (line);
   N* = 27/77 against the prediction; the comparison with the mixed-precision scheme (1.1/1.5); field
   error and mean loss stated briefly as observations.
6. **Discussion/conclusion.**

**Figures that carry it:**
- **Fig. A:** one panel per class of mode. Single-step D and κ against ω for BGK and increment
  collisions, with the closed-form floor line (no fit); and θ_rms against the walk law.
- **Fig. B:** residual error after one decay time against N on the line and on N×N, with slopes ½ and
  0 and the e_tr line. This shows the d-dependence and the crossover N* on one plot.

**Keep:** write-back, walk law and interventions, correction (with pairwise sums and subnormals), SR
martingale, RtN results, mixed-precision attribution, e_tr.

**Move to the confirmation section:** N×N comparisons (pooled ratios, equality withdrawn), field error,
mean loss, the mean-flow arms, sum capacity against N.

**Drop or reduce to a sentence:**
- stability digressions (Worthing; Kolmogorov multi-wavelength);
- the K(ν) analysis of the mean loss;
- the TRT store-floor mechanism paragraph (keep one clause);
- "nodes round differently".

---

## 7. The opposing case

**Reasons to keep the paper as it is:**
- The practical claim, that a fully 16-bit LBM reproduces a 2D flow nearly as well as the
  mixed-precision scheme, needs a 2D field. LBM readers judge accuracy on 2D/3D fields, not on a line.
- The N×N results are where the precision portability statement lives (field error, R against
  truncation). The registered runs, numbers pipeline and the four referee reports are built around them.
- A rewrite costs a revision cycle and invalidates checked text.
- The theory of §3 can be added to the present structure as one subsection without changing the
  setting. Most of its value (C–G's k = 0 mode, the d-scaling, the closed-form floor, N*) is available
  that way.
- A D1Q3-centred paper would lose:
  - the collision classes (in a D1Q3 fluid TRT = BGK and MRT is trivial);
  - the exact nonlinear solution, at the manuscript's Re, if it uses sound;
  - the advective feedback, if it uses advection–diffusion.

**What a specialist LBM referee would say to a D1Q3-centred paper:**
- "D1Q3 isothermal is not Galilean invariant and has no shear. Show the mechanism in 2D/3D."
- "The advection–diffusion case is C–G with a different stencil; incremental."
- "The sound wave at your Re steepens. What is the reference solution?"
- "Why should a user of D3Q19/D3Q27 with walls care?"
- "The conclusion that the residual grows as N^{1/2} is a 1D artefact; in 3D it falls."

The last point cuts the other way: it shows that the d-dependence must be shown on more than one d,
which the line plus N×N do.

**Recommendation:** do **not** rewrite around D1Q3. If anything is rewritten:
1. State the theory of §3 in general form.
2. Present D2Q9 on a line explicitly as the minimal carrier (a D1Q3 scalar advected by a D1Q3 fluid).
3. Use D1Q3 advection–diffusion only as the stated bridge to C–G (a paragraph, perhaps one panel).
4. Make N×N the confirmation of the dimension dependence.

Two theory results are worth adding even with no rewrite, and are cheap: the closed-form store floor
(γ = 1/(4 ln 2), d = 18γ, κ = 3γ/8) and N* ∝ ε_r^{−1/2} (27/77 predicted as ≈ 31/88).

How sure: ~70 % that the line + general theory beats both "as is" and "D1Q3-centred". ~85 % that a
D1Q3-only paper would be weaker for PRE.

---

## 8. Not verified

- Write-back operation counts (§3.3, P6 constants). Only the form D_floor + ω² D_def is argued.
- All RtN statements beyond C–G's criterion (P10, P11). The collision dependence of χ*. The ε_r² origin
  of the bias.
- The field-error sum (log N in 2D) and any mechanism for the mean loss.
- That increment-form MRT and TRT on the line decompose by groups as BGK does. True for a single rate,
  since all collisions coincide in exact arithmetic; not checked for TRT with ω_− ≠ ω.
- The O(U0y²) defect formula against `\vwDefect`.
- The steepening estimate (P9) beyond its order of magnitude.
- Whether the D2Q9→D1Q3 decomposition is published.
- C–G's Theorems 4.3–4.4 (seen only in a summary). The fetch agent could not confirm the journal
  reference "IMA J. Numer. Anal. 43, 1358 (2023)" (arXiv lists doi:10.1093/imanum/drac012, online
  2022). It should be checked once.
- N* uses e_m ≈ amplitude scatter only, ignoring the phase part.
