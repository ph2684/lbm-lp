# Reference check, v21.0.11 (commit 301214b)

Checked 2026-11-26 against `paper/main.tex` (not in this public snapshot) and `paper/refs.bib` (not in this public snapshot) at 301214b. Read-only for the paper.

Method.
- Bibliographic: every DOI resolved through the DOI handle API (`doi.org/api/handles/<doi>`) and compared field by field with Crossref (`api.crossref.org/works/<doi>`). The one entry without a DOI was searched on Crossref by title and authors.
- Context: every citing sentence was compared with the source. Sources were read by verification sub-agents from arXiv, institutional eprints, open-access publisher copies, or the ADS scan. "Full text read" means the source itself was read, not a summary. Section and equation numbers refer to the version named; the journal version may number differently.
- Line numbers are those of `paper/main.tex` at 301214b.

Counts: 82 bib entries, 27 cited, 0 `\cite` keys without an entry, 55 entries uncited (listed at the end).
Result: 27 DOIs or URLs checked; 3 bibliographic fixes needed (1 more optional); 3 citing sentences that overstate or misattribute, 6 minor precisions; 2 sources not reachable, 3 read at abstract level only.

## Summary table

| key | DOI resolves | bib fields | context verdict | read level |
|---|---|---|---|---|
| Adhikari2005 | yes | OK | OK (L56, L167) | full text (arXiv cond-mat/0402598v2) |
| Boghosian1997 | yes | OK | OK (L304) | full text (arXiv comp-gas/9602001) |
| Brouwer1937 | yes | OK | OK (L212) | full text, p. 149 of 5 (ADS scan) |
| Connolly2021 | yes | OK | OK (L50, L93) | full text (MIMS EPrint 2020.12) |
| Croci2023 | yes | OK | minor precision at L48 and L174; rest OK | full text (arXiv 2010.16225v2) |
| DuboisLallemand2009 | yes | **fix: malformed** | minor precision (L155) | full text (arXiv 0811.0599v3 source) |
| Dunweg2007 | yes | OK | OK (L56, L167) | full text (arXiv 0707.1581v1) |
| Fasi2023 | yes | OK | OK (L93) | full text (MIMS EPrint 2020.22) |
| Geier2015 | yes | OK | OK (L304) | full text (open-access author copy) |
| Ginzburg2008 | yes | OK | OK (L111 twice) | full text (publisher PDF) |
| Gray2016 | yes | OK | OK (L54) | full text (MDPI PDF) |
| GromacsManual | URL resolves | OK (anchor optional) | minor precision (L304) | full text (web page) |
| Higham2002 | yes | OK | could not verify (L86); standard | not reachable (SIAM subscription) |
| Higham2019 | yes | OK | OK as a group cite with Fasi2023 (L93) | full text (MIMS EPrint 2019.4) |
| Klower2020 | yes | OK | OK as a group cite (L50) | full text (ORA, published version) |
| Klower2022 | yes | OK | **overstates (L304)**; OK at L50 | full text (ORA, published version) |
| Latt2006 | yes | OK (pages range optional) | OK (L304) | full text (arXiv physics/0506157v1) |
| lbmlpRepo | repo is private | **fix before submission** | OK as a pointer (6 places) | n/a (own repository) |
| Lehmann2022 | yes | OK | **misattributes by implication (L258)**; OK at L54, L76 | full text (arXiv 2112.08926) |
| LucasKerswell2014 | yes | OK | minor precision (L135) | full text (arXiv 1308.3356v3) |
| MeshalkinSinai1961 | no DOI in bib; Crossref has one | **fix: add DOI** | could not verify (L135) | not reachable (Elsevier subscription) |
| Paxton2022 | yes | OK | OK as a group cite (L50) | full text (arXiv 2104.15076v1) |
| Pennycook2019 | yes | OK | **gloss is not their definition (L48)** | abstract only (Semantic Scholar API); precursor arXiv 1611.07409 read |
| Sanjeevi2018 | yes | OK | OK (L304) | full text (TU Delft repository, published version) |
| Skordos1993 | yes | OK | OK (L54, L76) | full text (arXiv comp-gas/9306002 PostScript) |
| Worthing1997 | yes | OK | could not verify the specific claim (L135) | abstract only (APS) |
| Zanetti1989 | yes | OK | OK at abstract level (L167) | abstract only (APS) |

## Bibliographic fixes

1. **DuboisLallemand2009**: the `journal` field holds "J. Stat. Mech. (2009) P06006"; there is no `year`, `volume` or `pages`, so REVTeX prints a broken reference. Corrected entry:

```bibtex
@article{DuboisLallemand2009,
  author  = {Dubois, F. and Lallemand, P.},
  title   = {Towards higher order lattice {B}oltzmann schemes},
  journal = {J. Stat. Mech.: Theory Exp.},
  volume  = {2009},
  number  = {06},
  pages   = {P06006},
  year    = {2009},
  doi     = {10.1088/1742-5468/2009/06/P06006},
}
```

2. **MeshalkinSinai1961**: no DOI. Crossref has the English translation with DOI 10.1016/0021-8928(62)90149-1 (vol. 25, issue 6, pp. 1700–1705, issued 1961). Authors and title match. Corrected entry:

```bibtex
@article{MeshalkinSinai1961,
  author  = {Meshalkin, L. D. and Sinai, Ya. G.},
  title   = {Investigation of the stability of a stationary solution of a system of equations for the plane movement of an incompressible viscous liquid},
  journal = {J. Appl. Math. Mech.},
  volume  = {25},
  number  = {6},
  pages   = {1700--1705},
  year    = {1961},
  doi     = {10.1016/0021-8928(62)90149-1}
}
```

3. **lbmlpRepo**: the GitHub repository is private at the time of this check, and the entry still carries its `\TBD` note. Before submission, archive a tagged public version with a DOI and cite that; the Data Availability sentence (L315) depends on it.

Optional.
- **Latt2006** (added from memory): DOI, authors, title, journal, volume and first page match Crossref. Crossref has issue 2–6 and pages 165–168; add `number = {2--6}` and `pages = {165--168}` if the full range is wanted. APS style prints only the first page, so the current entry renders correctly.
- **GromacsManual**: the URL resolves. The section has the anchor `#center-of-mass-motion`, which could be appended.
- **Worthing1997**: pages 2243–2253 in Crossref; the first page alone is APS style. No change.

All other fields (authors, initials, order, title, abbreviation, volume, first page or article number, year, DOI) match Crossref. Croci2023 was issued online in 2022; vol. 43 (2023) is the volume of record, so the year is right.

## Context problems

1. **Lehmann2022, L258**: misattributes by implication.
   - L258: "In a mixed-precision BGK scheme with a store rounded to nearest, the energy of a Taylor--Green vortex stops decaying at a low level~\cite{Lehmann2022}."
   - Source: Sec. 4.2 and Fig. 8 (D2Q9 SRT Taylor–Green). The energy plateaus in every format, FP64/FP32 and FP32/FP32 included. They place the plateaus near the truncation error squared of each number format and attribute them to floating-point error. Round-to-nearest stagnation is not mentioned.
   - The sentence is literally true of their FP32/16-bit runs, but in an RtN paragraph it reads as their finding about RtN.
   - Smallest true rewording: "In mixed-precision BGK runs, the energy of a Taylor--Green vortex stops decaying at a level set by the number format~\cite{Lehmann2022}." If RtN is to be named as the cause, say it is our reading: "..., which with a store rounded to nearest is the stagnation described above."

2. **Klower2022, L304**: overstates.
   - L304: "compensated time stepping holds the total mass of a 16-bit shallow-water model~\cite{Klower2022}."
   - Source: Sec. 5. The compensated time integration keeps the change of mass in Float16 below 0.002% over 500 days, against 0.05% without it. The paper says "conserves", with that number attached.
   - "Holds" reads as exact. Rewording: "compensated time stepping reduces the drift of the total mass of a 16-bit shallow-water model~\cite{Klower2022}."

3. **Pennycook2019, L48**: the gloss is not their definition (abstract level).
   - L48: "Performance portability, the retention of performance across platforms, is an established goal for codes~\cite{Pennycook2019}."
   - Source: the abstract says the term has been used informally and notes a lack of consensus on its meaning. The precursor paper by the same authors defines it as performance efficiency over a set of platforms on which the application runs correctly. "Established goal" is supported.
   - Rewording: "Performance portability, a consistent performance efficiency across platforms, is an established goal for codes~\cite{Pennycook2019}."

## Minor precisions (true as written, or nearly)

- **Croci2023, L48**: "Machines ... are now designed for machine-learning workloads, which compute in 16-bit floating-point formats~\cite{Croci2023}." Croci and Giles (Sec. 1, footnote 1) name machine learning as the driving force behind hardware support for 16-bit formats on GPUs, TPUs and CPUs. They do not say that machines are designed for ML. Closer: "Graphics processors and other accelerators increasingly support 16-bit floating-point formats, driven by machine-learning workloads~\cite{Croci2023}." A hardware source (the uncited Markidis2018) would carry this better than a numerical-analysis paper.
- **Croci2023, L174**: "Croci and Giles bound the global error of the heat equation by a sum of such terms over all modes." The mode sum (Sec. 4.2; Theorem 4.2, Eq. (44)) bounds the error from the final addition only; the rounding inside the increment is excluded (Remark 4.1). Closer: "bound the global error from the final addition by a sum ...". L167 already says this, so the change only makes L174 consistent with it.
- **DuboisLallemand2009, L155**: the excess decay of k²/12 follows from their Eqs. (3.29)–(3.31) and needs both Λ ≈ 0 and a small σ (ν = σ/3). It is not stated in the source; one derives it. Near ω = 2 both hold for BGK, so the sentence is true there. Closer: "for a collision with Λ ≈ 0 and small ν, as BGK and the delta-form collision have near ω = 2". The delta-form collision's σ values were not checked.
- **LucasKerswell2014, MeshalkinSinai1961, Worthing1997, L135**: "The periodic box holds one wavelength, since with two or more the wave is unstable at the Reynolds numbers used here."
  - Lucas–Kerswell (Sec. 1, Sec. 3) support linear instability of forced Kolmogorov flow with more than one forcing wavelength above a critical Re. They credit Meshalkin–Sinai with the linear instability result.
  - Caveats: all three concern forced, steady flow, not a decaying wave. Whether the Reynolds numbers used here exceed the critical value was not checked. Worthing et al. (abstract) study LB stability about shear-wave solutions without saying anything about the number of wavelengths. Meshalkin–Sinai could not be read.
  - If kept, consider "the forced flow is linearly unstable". The claim matters only on N×N nodes, since on 1×N nodes the flow cannot vary along x.
- **GromacsManual, L304**: "Restoring global totals every step is routine in molecular dynamics." The manual says the center-of-mass velocity is "normally set to zero at every step". Its stated reason is a slow drift from the update algorithm, not roundoff. The mdp default `nstcomm` is 100 steps, and the quantity reset is the total momentum only. Safer: "Removing the center-of-mass motion at regular intervals is routine in molecular dynamics".
- **Higham2019, L93**: the exact "at least 2p+2 bits" is not in Higham–Pranesh. They say the wider format needs a little more than twice the digits (Sec. 3.1, citing Figueroa, Roux and Rump). Fasi–Mikaitis state it exactly (Sec. 5, p ≤ p_h/2 − 1). The group cite is therefore correct. Roux2014 is in the bib but uncited; citing it here would add the primary source.

## Per entry

**Adhikari2005**. L56: "Fluctuating lattice Boltzmann schemes confine their noise to nonconserved moments"; L167: saturation at 1/[ω(2−ω)] "as in fluctuating lattice Boltzmann schemes". Source p. 4: the conserved null modes "have no dissipation and hence no noise". Eq. (9) gives the noise variance (λ_a+λ_b−λ_aλ_b), which is ω(2−ω) for one rate ω. Supports both. OK.

**Boghosian1997**. L304: "Integer lattice gases conserve them by construction". Sec. I: lattice gases have "the virtues of exact conservation laws". Sec. II contrasts this with the LBE, which loses exactness through roundoff; the integer collisions conserve mass and momentum exactly. OK.

**Brouwer1937**. L212: "Brouwer's t^{3/2} law for the root mean square of an integrated random walk". Sec. 2 (p. 149): for double integration the mean error is "1/6 n^{3/2}" for large n. "Mean error" is the period term for rms. OK. Pages 150–153 not read.

**Connolly2021**. L50: SR errors are mean independent with zero mean given all earlier ones. Lemmas 5.1–5.2: SR errors satisfy Model 4.7, E(δ_k | δ_1..δ_{k−1}) = 0. L93: the SR definition is their eq. (1.1), "mode 1". OK.

**Croci2023**. Six places.
- L48: minor precision, see above.
- L50, heat equation in low precision: Abstract. OK.
- L50, RtN stagnation below half an ulp: Sec. 3.3, Eqs. (37)–(39). OK.
- L50, SR bound with Δt^{-1/4} (1D), |log Δt|^{1/2} (2D), bounded (3D) at fixed Δt/Δx²: Sec. 4.2, p. 15, and Table 2, row "SR, L2". OK. Strictly, the measure is the root of the expected mean square, which bounds the expected rms.
- L50, "a form called the delta form": Sec. 2.2 after Eq. (11), "the delta form of the scheme", in which the increment is computed first and then added. OK; their term.
- L50, the final addition leads, the increment is bounded only in the worst case and left to experiment: Eqs. (14)–(15), Theorem 3.4, Remark 4.1 ("our theory does not show that the θ error term is negligible"), and Remark 5.3. OK. That the final addition dominates is shown by experiment, not proved.
- L56 and L167, fixed boundary values remove the k=0 mode: Eq. (4) has Dirichlet data, and the sine modes have k ≥ 1 with |S|<1. OK; "lacks this walk" is our inference from this.
- L118, "as the schemes of Croci and Giles do": they also test non-delta variants (Sec. 3, Fig. 2), but recommend and use the delta form from Sec. 5 onward. OK.
- L167, martingale accumulation bounded for the final addition only: Sec. 4.2, Eqs. (54)–(59). OK.
- L174: minor precision, see above.

**DuboisLallemand2009**. Bib fix and minor precision, see above.

**Dunweg2007**. L56: Abstract, "all non-conserved modes should be thermalized"; conserved modes carry no noise (Sec. IV). L167: Eqs. (49) and (51), noise amplitude (1−γ²)^{1/2} with γ = 1−ω. OK.

**Fasi2023**. L93: Sec. 5 at Eq. (5.1), p ≤ p_h/2 − 1, that is p_h ≥ 2p+2, makes double rounding innocuous for +, −, ×, ÷ and sqrt under round-to-nearest. Each operation runs in hardware and is rounded once. OK.

**Geier2015**. L304: "Regularized and cumulant collisions are of this kind" (rebuild every population from moments). Secs. 4.1–4.5: populations go to central moments, then to cumulants, are relaxed, and are transformed back to distributions. OK. It is the canonical 3D cumulant reference; the earlier cascaded and cumulant work by the same group is not needed for "of this kind".

**Ginzburg2008**. L111: TRT relaxes even and odd nonequilibrium parts at two rates. L111: ω₋ = 2−ω gives Λ = 1/4. Eq. (2.4), p. 431, defines Λ_e and Λ_o; with λ = −ω, Λ_eo = (1/ω−1/2)(1/ω₋−1/2), as in the manuscript. p. 429 names Λ_eo = 1/4 as a value with remarkable properties. Algebra: (2−ω)/(2ω) · ω/(2(2−ω)) = 1/4 for every ω in (0,2). OK. The paper does not state the choice ω₋ = 2−ω explicitly; the identity is elementary.

**Gray2016**. L54: Sec. 2, Eq. (10): a perturbation from the zero-velocity distribution is stored, "as was suggested by Skordos", motivated by memory bandwidth (MRT, FP32 against FP64). OK.

**GromacsManual**. Minor precision, see above.

**Higham2002**. L86: fl(·) is the rounding to the working format, applied to each operation in the order written. The book is not open: the SIAM front matter and chapter PDFs return 403. Croci–Giles (Sec. 2.1) and Connolly et al. (Sec. 2) both cite this book for fl(x op y) = (x op y)(1+δ), §2.2. Could not verify directly; standard use, low risk.

**Higham2019**. L93: Sec. 3.1, Simulation 3.1: compute in fp32 or fp64, then round to the target format; double rounding is innocuous given a little more than twice the digits. See minor precisions.

**Klower2020**. L50 group cite: uses rescaling (Sec. 3.1), reordering, mixed precision and posits; no compensated summation, no SR. It carries "rescaling" in the group. OK.

**Klower2022**. L50: rescaling (Secs. 2–3) and compensated time integration (Sec. 4, Kahan-type compensation of the tendency addition in RK4); no SR. OK as a group cite. L304: overstates, see above.

**Latt2006**. L304: Eq. (10) rebuilds the nonequilibrium part from Π^neq; Eq. (12) gives the outgoing population as equilibrium plus (1−ω) times the rebuilt part, which "still conserves mass and momentum exactly". Every population is rebuilt from ρ, u and Π^neq. OK, and it is the standard reference for regularized collisions. Note: the arXiv title says "regularized non-equilibrium distribution functions"; the bib title follows the journal, which is correct.

**lbmlpRepo**. Cited at L88, L135, L157, L167, L287, L315 as the location of conditions, run records and exact-arithmetic checks. Not content-checked here; see bib fix 3.

**Lehmann2022**.
- L54: "store the populations as deviations ... in 16 bits rounded to nearest, and compute in 32 bits in a fixed order of operations". Sec. 2.2: f_i − w_i shifting, and equation (3) must be used "without changing the order of operations". Sec. 3.1.3: FP16 and FP16S store through `vstore_half_rte` (round to nearest even). FP16C and the posit converters round to nearest by adding one below the cut. FP32 arithmetic with 16-bit storage. OK. "Fixed order" is their prescription for the equilibrium, not the whole step.
- L54: "32-bit arithmetic and shifted 16-bit storage"; formats FP16, FP16S, FP16C and 16-bit posits, but not bfloat16. Confirmed; bfloat16 does not appear. They also describe INT16S and dismiss it; omitting it is harmless.
- L54, "differs ... in the collision": they use SRT (BGK) for the fluid tests and MRT for the capsule test. Consistent.
- L76, "found this shifting essential for 16-bit storage": the introduction calls it "absolutely crucial for the 16-bit compression"; Sec. 4.1 says the 16-bit formats are unfeasible without it. OK.
- L258: misattributes by implication, see above.

**LucasKerswell2014**. Minor precision, see above. p. 2 credits Marchioro (1986) with global stability for one forcing wavelength in a square box. That stability result is Marchioro's, not Meshalkin–Sinai's.

**MeshalkinSinai1961**. Bib fix (DOI). Not reachable (Elsevier subscription, or the Russian original in PMM 25, 1140). Known secondhand as the linear long-wave instability of Kolmogorov flow, which fits "with two or more the wave is unstable" for the forced flow.

**Paxton2022**. L50 group cite: SR in emulated reduced precision, Abstract. It names compensated summation only as an alternative (Sec. 4). It carries "SR" in the group. OK.

**Pennycook2019**. See context problem 3. Abstract only; the full text is paywalled (ScienceDirect returned 403).

**Sanjeevi2018**. L304: "used in the LBM for the mass lost at curved walls". Sec. III B, "Forced mass conservation schemes": Cases 3 and 4 add the global mass change per step back over the fluid nodes; the conclusions recommend Case 3 with interpolated bounce-back. OK.

**Skordos1993**. L54 and L76: Sec. 6, "Numerical Roundoff", Eq. (15): populations minus w_0⟨ρ⟩, with ⟨ρ⟩ typically one, to reduce roundoff in the equilibrium. That is a deviation from the rest state. OK. He presents it as a change of variables in 32- or 64-bit arithmetic, not a storage format; the manuscript does not claim otherwise. The arXiv id is comp-gas/9306002; the bib has no eprint field, so nothing to fix.

**Worthing1997**. L135: abstract only. von Neumann stability of the 9-velocity BGK model about time-dependent shear-wave solutions, with physical instabilities read through inviscid theory. Relevant, but the abstract does not address the number of wavelengths. Full text needs an APS subscription.

**Zanetti1989**. L167: "Lattice gases have conserved quantities of this origin". Abstract: the hexagonal lattice gas has extra hydrodynamic modes, whose conserved quantities come from particles on a regular lattice that only hop to nearest neighbors. That matches "of this origin" (lattice structure and nearest-neighbor hops). Abstract only; full text needs an APS subscription.

## Uncited entries (55)

Januszewski2014, Ataei2024, Chen2026, Kummerlaender2026, Tiribocchi2023, Bosch2015PRE, Bosch2015, Guo2002, Barad2026, Croci2022, Roux2014, Markidis2018, Namura2021, MNCore, Latt2021, Bauer2021walberla, Bauer2021lbmpy, PalabosCode, WalberlaCode, LbmpyCode, Street1957, Kruger2009, Coreixas2020, Guo2015, Zou1997, Console2014, Ozaki2012, Ootomo2024, Ozaki2026, Ootomo2022, He1997, Nowicki2010, SM, HighamMary2022, Abdelfattah2021, Succi2022, Lallemand2000, Jackson1970, Liu1969, Widrow2008, Parker1971, Kaneko1973, Schuchman1964, Gray1993, Dellar2001, dHumieres2002, dHumieres2009, Gillespie1996, Fasi2021, Ichimura2018, Dellar2013, Huskey1949, ReinSpiegel2015, ReinTamayo2018, Edwards1997.

BibTeX prints only cited entries, so these do not reach the PDF. They were not checked. `SM` (the Supplemental Material note) is uncited, and `main.tex` does not mention a Supplemental Material, so this is consistent.

## Not reached

- Higham2002: SIAM subscription or a library copy.
- MeshalkinSinai1961: Elsevier subscription, or the Russian original.
- Read at abstract level only (APS or ScienceDirect subscription): Pennycook2019, Worthing1997, Zanetti1989.
- Brouwer1937: page 149 of 5 read; the claim is on that page.
