# v16 stage 1: the theory against the records, the 1 × N stock, and an outline (no run)

Base: v15.2 as frozen (main 3b06b6d). Theory study: `notes/v16-theory-study.md` (copied
unchanged). No run: `tests/test_v16_groups.py` (exact rational arithmetic) and `scripts/v16_stage1.py` (seconds of
numpy over committed records, output `results/v16_stage1.json`). Registration draft for stage 2: `notes/v16-prereg.md`.

## 1. The decomposition: what is exactly true

On 1 × N nodes streaming moves every population along y only, so for each level c_y ∈ {0, ±1} the level moments
g = Σ_cx f, h = Σ_cx c_x f, p = Σ_cx c_x² f stream as D1Q3 populations. Tested exactly (`tests/test_v16_groups.py`):

- g^eq is the D1Q3 isothermal equilibrium in (ρ, u_y) with no u_x; h^eq = w̃_cy j_x (1 + 3 c_y u_y), linear in u_y.
- **BGK, the projected collision, increment-form MRT with every rate ω, and TRT with any ω_−**: g evolves on its own
  (a D1Q3 fluid); h depends on g only through ρ and u_y (a D1Q3 scalar advected by u_y); p is driven by g and h and
  feeds nothing back. The coupling is one-way, not absent. For BGK, g and h follow the explicit D1Q3 BGK updates. For
  TRT, h follows a D1Q3 two-rate update: its flux Σ c_y h relaxes at ω and its c_y-even part (the rest level) at ω_−.
  g follows D1Q3 BGK, because its c_y-odd non-equilibrium is zero, so TRT = BGK on the fluid.
- **MRT in the Lallemand–Luo basis**: h separates for any rates, since every odd-in-c_x moment (j_x, q_x, p_xy) is
  built from h alone. The q_y rate touches only p, so the "l4" rates also separate. The fluid stays autonomous only if
  s_e = s_ν: otherwise p enters the non-conserved moment Σ c_y² f of g with weight (s_e − s_ν)/2 (checked exactly), and
  the wave drives the fluid at O(k U²). The manuscript uses only single-rate MRT, so this case does not arise there.
- In 16-bit arithmetic every rounding acts on a population f_{0,cy} = g − p or f_{±1,cy} = (p ± h)/2, so it couples all
  three groups. At rest the stored g sums vanish, but their populations carry the wave (F_{±1,±1} = ±3u_x + 3u_x²,
  F_{0,±1} = −6u_x²). The walk of J_y is therefore fed by the scalar's populations, as the study says.

## 2. Closed forms against the records (no run)

| prediction | verdict | numbers | records |
|---|---|---|---|
| store floor, γ = 1/(4 ln 2): d_y = 18γ = 6.49, d_x = d_M = 162γ = 58.4, κ = 3γ/8 = 0.135 | **confirmed, with the exact ulp**; γ is the binade average only | measured/exact-ulp floor: J_x gm 0.99 (0.94–1.05, 42 rows), M 1.00, κ gm 1.00 (0.53–1.43, 450 samples), N × N d_y gm 1.00 (0.81–1.22) and κ 0.98; measured/γ form: J_x 0.85 at U = 0.01, κ 1.04, d_y 1.02 | v13 M1 (`v13_momentum.json`, 1 × 32, U = 0.01), v13 M2 (`v13_pred.json`, 1 × N), v14 V c (`v14V.json`, N × N, U = 0.08, λt = 0–1) |
| dependence on the binade position | **confirmed, range corrected** | exact over one binade at small U: d_y 4.34–7.90 (−33/+22 %), κ 0.081–0.175 (−40/+30 %). At U = 0.08 the u_x² part of the populations moves d_y as well (6.25 at 0.08, 4.57 at 0.01, the same binade position) | computed |
| D_BGK = D_floor + ω² D_def, D_def independent of ω | **confirmed in form; constant not predicted** | slope of log(D_BGK − D_inc) on log ω: J_x 2.03 (FP16), 1.93 (BF16); κ 2.01, 2.01 (CV of D_def 5–7 %). D_def/D_floor: 25–36 for J_x at U = 0.01; κ ≈ 20; J_y at U = 0.08 (N × N, ω = 1.95) ≈ 3. The study's operation count (25–30) does not hold across components | v13 M1, v13 M2, v14 V c |
| residual after correction ∝ N^(1−d/2) | **d = 2 consistent; d = 1 cannot be decided** | N × N: amplitude sd / ε[κ_floor/(4π²ν)]^½ = 1.35, 0.90, 0.92, 0.74 (BF16, N = 24–96), 1.16, 1.10, 0.90, 0.66 (FP16); exponents −0.20 and +0.07. No corrected SR run on 1 × N exists. The amplitude part on 1 × N is Eq. (sr) of the manuscript (∝ N/χ), which holds at 93 % of 196 points, but the registered N_y criterion of the variance law failed narrowly (78 % of lines) | `v15_1_mass.json` A, `sr_law_*` |
| N* ∝ ε^(−½), 31/88 | **confirmed with a correction** | the study used the amplitude only. The phase scatter adds κ_⊥ = γ/8 = κ/3 (projection on cos ky; same decay), so e_m = (4/3)^½ × amplitude sd, giving N* = 28.5 (BF16) and 80.7 (FP16) against 27 and 77 measured. The ratio √8 is no test of the theory: any N-independent e_m ∝ ε gives it | `v15_1_mass.json` A |
| defect with a cross-flow, ν(1 − 3V²) | **confirmed** | 1.92 % at V = 0.08 against `\vwDefect` = 1.9 %. It is the cubic-velocity error of the D2Q9 equilibrium; in the D1Q3 reading, the scalar's equilibrium is linear in u_y | `paper/v15_1_numbers.tex` |

Where the study is wrong or loose: (i) "groups do not mix" → one-way coupling, and TRT and single-rate collisions are
covered; (ii) ±35 % → −33/+22 % for d_y, plus a u_x² effect at U = 0.08; (iii) the D_def constant; (iv) N* from the
amplitude alone, and √8 as evidence; (v) the residual ∝ N^½ on the line is new evidence only for the phase part.
New consequence: e_m ∝ ε N^(1−d/2) against e_tr ∝ N^−2 gives N* ∝ ε^(−1/(3−d/2)): ε^(−2/5) on 1 × N (ratio 2.30 between
formats), ε^(−½) on N × N (2.83).

## 3. Stock of 1 × N records (v15.2 kernel and constants?)

The kernels are bit-identical across versions for BGK, projected and increment MRT (`_colx` = `_colz` = `_sq` at
N_x = 1, tests and self-tests). The TRT odd constant changed in v14 (block W reran the TRT single steps and the RtN
store arms). The correction of both totals and the FP32 pairwise sums (v15.1/v15.2) were never run under SR on 1 × N.

| result needed on 1 × N | records | version, kernel | still valid for v15.2 | rerun |
|---|---|---|---|---|
| shared part: martingale Eq. (sr), κ vs ω, 1/χ | sr-law WP1–3, v11 K1/K3, v13 M2/M3 | pre-v11 to v13, `_colx` | yes (TRT rows old form, unused) | no |
| RtN stagnation, χ* by collision | v11 K1-RtN, K7, `stagnation.md` | v11, `_colx` | yes | no |
| write-back: ΔJ, ΔM, κ per step vs ω; store floor | v13 M1, v12 momentum (moment space), v14W a (TRT new form), v13c D | v12–v14 | yes; all at U = 0.01 except v13c D | optional block W (U = 0.08, one figure) |
| walk law, four tests, D sampled | v13d T1–T4, v14R | v13–v14, `_colz`/`_sq` | yes (28 old-form TRT runs already removed) | no |
| mass term with a flow along y | single-step ΔM only; v13c F (cross-flow, std, no correction) | v13 | no run-long mass lag on 1 × N | **block M** |
| correction of mass and momentum | v15.1 C1 and §10: RtN only, 1 × 24 and 1 × 38 | v15.1, `_sq` | RtN arms only | **block L** (SR) |
| comparison with the mixed-precision scheme | block T T6/T7: RtN store only | v14 | no SR store, no correction | **block L** |
| RtN bias | sr-law WP1 (mean β); v15.1 C1 at rest (BF16 −1.7 to −1.9 %, two lattices) | | no N dependence on 1 × N | **block R** |
| truncation e_tr = k²/12 (2e_tr from equilibrium) | `v14M_trunc` (136 runs, N_x = 1), v15.1 review check §5 | v14–v15.1 | yes | no |

RtN on N_x = 1 with TRT: under the mixed-precision scheme with an RtN store, TRT at Λ = 1/4 stalls at 4 of 6 lattices
(mean amplitude error +1.70 at χ = 0.03 and 0.1), in both forms of the odd constant (block T T6, v14W Wc2); BGK and
increment MRT in the same arms do not, and N × N does not. Not explained. The D1Q3 reading gives a candidate (not
tested): the scalar's c_y-even part relaxes at ω_− = 2 − ω, so its increment ω_− h^neq falls below half a spacing
first. Fully 16-bit TRT thresholds exist only for generic rates (`counterexamples_C.md`).

## 4. Outline of v16 (title unchanged)

1. **Introduction**: precision portability; Croci and Giles (a linear parabolic problem, the heat equation once); the
   two structures of the LBM (conserved moments rebuilt by the collision; a conserved advecting velocity); the
   question; one paragraph of results.
2. **Scheme, rounding, and measurement**: A. D2Q9 on 1 × N nodes, shifted storage. **One paragraph and one equation**:
   the level moments g, h and their equilibria; a D1Q3 scalar j_x advected by a D1Q3 fluid, one-way coupled, coupled
   both ways only by rounding (N × N nodes in Sec. IV). B. Rounding: SR, RtN, the mixed-precision scheme, the companion.
   C. Collisions. D. Flow and measurement (κ, D, e_m, e_tr; hats on computed quantities).
3. **Roundoff on 1 × N nodes** (each subsection: mechanism, then its test):
   A. The three classes of modes (kinetic; k ≠ 0, a martingale, Eq. (sr) and the RtN stagnation of Croci and Giles;
   k = 0, the totals, which a Dirichlet problem lacks). B. Write-back (identity; BGK ∝ ω²) and the store floor in
   closed form (γ; TRT one clause). C. Walk of the totals and the advective displacement (Eq. (walk), four tests).
   D. Mass lag with a flow along y (Eq. (mass)). E. Correction: back to the situation of Croci and Giles; the residual
   ∝ N^½, against e_tr; the mixed-precision scheme. F. RtN: no stagnation with an increment collision, a bias ∝ N².
4. **N × N nodes**: averaging N_x^−½; residual independent of N (d = 2) and N* ∝ ε^−½; the pooled comparison
   (1.1 mode, 1.5 field; equality withdrawn at three conditions, one sentence); FP32 pairwise sums and subnormals
   against N; field error and mean loss of amplitude (one paragraph, observations); RtN with the correction in quanta.
5. **Discussion**: the C–G mode sum (what it excludes, what nonlinearity does with it, what the correction restores);
   dimension dependence (d = 3 falls); scope; other routes to the totals.
6. **Conclusion**. **Appendix**: operation order.

Figures: **1** one SR step against ω on 1 × N, (a) ΔJ and ΔM, (b) κ, the exact floor as a line (existing v13 M1/M2, or
block W). **2** walk on 1 × N, (a) θ against k∫V per replica, (b) θ_rms against Eq. (walk) (existing; N × N points
move to Sec. IV text). **3** e_m after one decay time against N: 1 × N (slope ½, block L) and N × N (slope 0, v15.1),
both formats, both schemes, e_tr line (new). **4** RtN amplitude bias against N on 1 × N and N × N, with the SR mean
loss (block R + v15.2).

v15.2 material: **kept** (rebased on 1 × N): Secs. III A–D, the RtN results. **Moved to Sec. IV**: N_x averaging,
pooled ratios, field error, mean loss, FP32 sum capacity, RtN with quanta and the RtN store, the mean-flow arms.
**One sentence**: stability bound (Worthing), multi-wavelength test, K(ν) of the mean loss, "nodes round differently",
the M3/M4 edge failures (one clause pointing to the repository). **Dropped**: Fig. 4 of v15.2 (phase per replica,
N × N RtN), the Kolmogorov references with it, the D1Q3 probe (no sentence: its result, that the walk dominates only
at a wave Reynolds number a D1Q3 sound wave cannot reach, defends the choice of setting).

Abstract, five claims:
1. Croci and Giles; every operation of a D2Q9 LBM rounded to 16 bits, a shear wave on 1 × N nodes, which in exact
   arithmetic is a scalar advected by a one-dimensional fluid; N × N nodes as a confirmation.
2. BGK writes ω times the rounding defect of its rebuilt equilibrium into the conserved moments; an increment
   collision leaves only the rounding of the store, whose variance follows from the spacing of the format.
3. That rounding makes the totals walk, the mode a problem with fixed boundary values lacks; through the nonlinear
   equilibrium the mean flow displaces the wave, by laws without fitted parameters; restoring the totals each step
   from pairwise sums in 32 bits removes it.
4. Then the remaining roundoff behaves as in the linear parabolic problem, with its dimension dependence: it grows as
   N^½ on 1 × N and does not change with N on N × N, so it overtakes the truncation error on fine lattices. One sentence
   of ratios: about 1.1 (wave mode) and 1.5 (field) times the error of the mixed-precision scheme.
5. Under RtN an increment collision does not stagnate but is biased, by an amount growing about as N².

## 5. Not verified here

The κ_⊥ = κ/3 phase share (derived; on N × N θ_rms/sd(a) is 0.49–1.04, mean about 0.7). The TRT-RtN candidate. That
a per-node RtN bias does not average over x (block R tests it). The literature status of the D2Q9 → D1Q3 reduction.
C–G's Theorems 4.3–4.4 and the journal reference (study §8). Whether the sampled single-step records at U = 0.01
suffice for Fig. 1 (block W would put it at U = 0.08).

## 6. Croci and Giles: what their stochastic-rounding bound says, and how Eq. (sd) maps onto it

Read: arXiv 2010.16225v2 (HTML, Secs. 2–4, Table 2; the conclusions and appendices not read); Crossref
10.1093/imanum/drac012: IMA J. Numer. Anal. 43(3), 1358–1390, online 2022-04-22, print 2023 (the abstract's reference
"43, 1358 (2023)" is right). There is no numbered SR theorem: the global bounds are the displayed Eqs. (63)–(64) and an
unnumbered L2 bound of Sec. 4.2, built on Lemma 4.1 (SR errors independent, zero conditional mean) and Theorem 4.2
(Σ_k 1/(1 − S(s_k)²) ≤ φ_d(Δt), φ_1 = CΔt^−1, φ_2 = CΔt^−1|log(λ^−1Δt)|, φ_3 = CΔt^−3/2). Quantity: the global error
E^n = Û^n − U^n of the heat equation on (0, 1)^d, central differences, any Runge–Kutta method in delta form, fixed
λ = Δt/h²; bounds on E[‖E^n‖²]^½ in the L∞ and discrete L2 norms. L2 bound: E[‖E^n‖²_L2]^½ ≤ ε λ^−d/4 Δt^d/4 √φ_d(Δt),
"O(Δt^−1/4) in 1D, O(|log(λ^−1Δt)|^1/2) in 2D and O(1) in 3D for fixed λ". Table 2 (SR, L∞): ε Δt^−1/4 ℓ^½, ε ℓ, ε ℓ^½.

Mapping for one mode: the k-th term of the bound is ε² h^d/(1 − S(s_k)²). For the lowest mode 1 − S² ∝ Δt, so the term is
∝ ε² h^d Δt^−1 = ε² λ^−1 h^(d−2) ∝ ε² N^(2−d) at fixed λ: the variance of Eq. (sd), N^(2−d) on N^d nodes. The global bound
agrees with it in one dimension (Δt^−1/4 ∝ N^½) and, up to a logarithm, in two; in three dimensions φ_3 is dominated by
the high modes, so their global bound is O(1) while the wave mode alone falls as N^−½. "The same dependence on the
dimension" was therefore replaced in v16 by the statement for the lowest mode and the global bound as they state it.
