# Kinetic collapse: one threshold variable for omega < 1 and omega >= 1?

Base: main 8418a3d.  Script `scripts/kinetic_collapse.py`; results `results/kinetic_collapse.{md,json}`,
`results/kinetic_runs.jsonl`, figure `results/fig_kinetic_collapse.{pdf,png}`.  Re-analysis of committed rows
plus one direct check (136 short column runs, host A tsp 84, 91 s; analysis host A tsp 85).  Builds on
`notes/sqrt-nu-theory.md` (OU ghost dither), `notes/mechanism-runs.md` (exact kicks, AR(1) per eigenmode) and
`notes/q-pin-ftcs-gap.md` (sets Q, R, omega = 1 lock).

## What was tested

Threshold points are the beta = -1/2 crossings along the fixed-chi lines (24 crossings, 0.3 <= chi <= 3, both
formats, omega = 1 exactly excluded).  Each candidate V is scored by the scatter of ln chi* at fixed nu, with
one constant per format, so variables with different powers of chi are comparable.  The beta crossover fit on
all 301 design points is the second score.  Bootstrap over crossings (1000) and over design points (200).

## Results

1. **Data.**  372 design points, 301 in the fits.  fp16 nu 4e-4 to 0.5, N 8 to 256; bf16 nu 3e-3 to 0.5,
   N 8 to 96; omega 0.50 to 1.995.  Each chi line sweeps nu over 1.5 to 3 decades and the lines span 10x in chi,
   so (nu, k) fill a 2-D band.  Twelve near-duplicate pairs (same N, chi within 1 %, other seed) agree to a
   median 0.008 in beta, but one pair at omega ~ 0.5 differs by 0.71 (-0.29 vs -1.00).  omega = 1 rows are
   listed apart: -1.000 up to chi 1.4, -0.04 to -0.07 at chi = 2.
   * The omega ~ 0.5 pair is not bistability.  Within each configuration the 16 replicas agree (-0.29: replica
     range -0.32 to -0.21, s.e. 0.007; -1.00: s.e. 0).  The difference is between configurations at
     omega = 0.500 and 0.501.
   * They sit on a steep edge of beta at the low end of the sampled range, not on an isolated point.  With
     omega = 0.49 added on the same design (Sec. 5), beta on the chi <= 1 lines goes from -1.00 (0.49) to about
     0 (0.51): fp16 chi 0.7 gives -1.000 / -1.000 / -0.03 at 0.49 / 0.50 / 0.51, and chi 1 gives
     -1.00 / -0.28 / +0.15.  The exact point is never below both neighbours (0 of 8 lines).
   * This corrects the previous version of this note, which called omega = 0.5 "a second arithmetic point".
     That came from comparing it with the upper neighbour only.  The edge is probably the upper boundary of a
     second stall region below omega = 0.5, which was not mapped.
   * Leaving the 8 omega = 0.5 rows out barely moves the scores.  The OU-rms scatter stays at 0.26
     (0.17-0.33), and chi/sqrt(nu) drops from 0.51 to 0.43 (one crossing at omega = 0.505 on the edge goes),
     so the ranking is unchanged.
2. **Navier-Stokes holds below omega = 1.**  The exact shear-mode rate of the linear D2Q9 BGK map deviates
   from nu k^2 by tau (1 - tau) k^2 / 3 to leading order: zero at omega = 1, slower below.  At the crossings
   the deviation is at most 4 % (at omega -> 2, tau k = 0.35), and at most 1.1 % on every omega < 1 row.  The
   measured fp64 rates match the eigenvalue to 5e-4.  So the return of decay below omega = 1 is a round-off
   effect inside the hydrodynamic regime.
3. **One curve over all omega: chi [omega (2 - omega)]^-1/2.**

   | variable (one constant per format) | scatter of ln chi* (95 %) | beta rms, all / omega > 1 / omega < 1 |
   |---|---|---|
   | chi [omega(2-omega)]^-1/2 (OU rms) | 0.26 (0.17-0.33) | 0.219 / 0.146 / 0.235 |
   | chi (2 sigma)^-1/2 | 0.34 (0.22-0.40) | 0.283 / 0.115 / 0.303 |
   | tau k (= chi g2 up to a constant) | 0.39 (0.20-0.51) | 0.215 / 0.126 / 0.228 |
   | chi/sqrt(nu) (baseline) | 0.51 (0.33-0.60) | 0.332 / 0.114 / 0.358 |
   | chi alone | 0.51 | 0.308 / 0.312 / 0.264 |
   | best chi/nu^q, q fitted: q = 0.25 (0.15-0.35) | 0.36 | 0.283 |

   * The OU-rms form beats the baseline by -0.25 in scatter (paired 95 %: -0.37 to -0.07).  It beats every
     power of nu.  It is the geometric mean of chi and (tau k)^2/eps, the kinetic analogue of
     chi/sqrt(nu) = (chi k^2/eps)^1/2 with tau k in place of k.
   * Thresholds: chi* [omega(2-omega)]^-1/2 = 1.03 (fp16) and 1.19 (bf16).  The ratio of 1.16 is the same
     format residual as in the manuscript; in tau k this means tau k* ~ (eps)^1/2 (0.056 and 0.173).
   * With a free exponent, chi (6 g2)^p, the crossings pick p = 0.60 (0.50-0.90).  The beta rms is flat for
     p >= 0.7, so it does not pin p; tau k (p = 1) is inside the band only at its edge.
   * On omega > 1 alone the baseline is still slightly better (0.114 vs 0.146).  q = 1/2 is the omega -> 2
     limit of the OU form, since omega (2 - omega) -> 24 nu.
   * Where it fails: the narrow stall around omega = 1 (fp16 chi 1.4 stalls at omega = 1.00 to 1.03, chi* = 1.4,
     above every smooth curve) and the noisy omega ~ 0.5 end.
4. **nu vs L.**
   * nu alone (abs(1 - omega)) and L alone (k) give beta rms 0.374 and 0.371; chi/nu and k are the same
     collapse on this data.
   * The stall window is pinned to omega = 1, not to a size.  Over 7 windows the centres scatter by 0.07 in
     ln omega but 0.62 in ln N, and N at the centre follows N(omega = 1) = 2 pi (6 chi eps)^-1/2 within 15 %
     in both formats.
   * This feature is what separates nu from L.  Within one format any V(chi, nu) is also a function of
     (chi, N), so the power law alone could never do it.
5. **Direct check: kicks grow with omega, so the OU dither does not explain omega < 1.**
   * The exact round-off kick per step and level is s = 0.78 omega^0.80 ulp in both formats (rms 0.10 in ln s,
     68 runs per format).  It is 0.45 at omega = 0.5 and 1.35 at 1.9.  It does not vanish at omega = 1
     (0.6 to 1.0), but at omega = 1 it is all G_eq round-off (next bullet).
   * What s contains.  The leave-one-out split of `results/kinetic_kick_split.json` (72 configurations, chi
     0.7 / 1 / 1.4, omega 0.5 to 1.9; ulp per level):

     | part | omega = 0.5 | 0.51 | 0.9 | 1.0 | 1.02 | 1.1 | 1.5 | 1.9 |
     |---|---|---|---|---|---|---|---|---|
     | G_eq (moment sums, u, P, f_eq) | 0.48-0.53 | 0.47-0.52 | 0.66-0.84 | 0.66-1.06 | 0.69-1.02 | 0.66-1.02 | 0.95-1.16 | 1.30-1.37 |
     | neq = rnd(G - G_eq) | <= 0.05 | <= 0.05 | <= 0.03 | <= 0.03 | <= 0.03 | <= 0.03 | <= 0.05 | <= 0.12 |
     | bracket rnd(rnd(sigma neq) - neq) | 0.01-0.08 | 0.11-0.15 | 0.10-0.21 | 0 | 0.09-0.33 | 0.12-0.17 | 0 | 0.17-0.27 |
     | final rnd(G_eq + bracket) | 0.24-0.26 | 0.21-0.22 | 0.19-0.24 | 0 | 0.22-0.26 | 0.20-0.23 | 0.21-0.23 | 0.19-0.23 |
     | all | 0.44-0.49 | 0.42-0.49 | 0.64-0.83 | 0.63-1.03 | 0.68-1.01 | 0.64-0.99 | 0.93-1.14 | 1.29-1.36 |

   * The G_eq part carries 76-100 % of the variance everywhere, and it alone gives s ~ omega^0.8.  The reason:
     post = omega G_eq + (1 - omega) G, so the round-off of G_eq enters with weight omega.
   * The bracket and the final rounding are the only parts that carry the non-equilibrium state.  Both are
     exactly 0 only at omega = 1.  At omega = 1.5 the bracket is also 0 (sigma = 0.5, exact
     halving) but the final rounding remains; at omega = 0.5 the bracket is small (0.01-0.08, sigma = 1.5 needs
     one extra bit) but the final rounding remains.
   * Reconciliation with `notes/q-pin-ftcs-gap.md` / `results/omega_one.md`: they do not disagree.  That note
     says the relaxation bracket is exactly zero at sigma = 1, so post = G_eq and the non-equilibrium memory
     disappears.  The split confirms it (bracket = final = 0).  The kick that remains at omega = 1 is the G_eq
     round-off, a deterministic function of the rounded mass and momentum of the same node, with no hidden
     state to dither.
   * So the omega = 1 stall depends on the memory-carrying parts (bracket + final) vanishing, not on the total
     kick.  My earlier wording "the kick does not vanish at omega = 1" was true of the total and misleading
     about the mechanism.
   * omega = 0.5 and 1.5 against their neighbours (`results/kinetic_points.jsonl`, 64 runs: omega = 0.49 / 0.50
     / 0.51 and 1.45 / 1.49 / 1.50 / 1.51 / 1.55, chi 0.7 / 1 / 1.4 / 2, both formats, same seeds and protocol,
     host A tsp 88).  Neither exact point is an arithmetic point like omega = 1: on 0 of 8 lines does the exact
     point sit below both neighbours (by > 3 s.e.).
   * omega = 1.5: beta(exact) minus the mean of its +-0.01 neighbours is +0.09 (median, range -0.14 to +0.16).
     The exact point stalls slightly less, not more.
   * At omega = 1.5 the bracket is exactly 0 (sigma = 0.5, exact halving) against 0.05-0.15 at the neighbours,
     and the final rounding stays at 0.21-0.23.  So a vanishing bracket alone does not produce a stall; the
     final rounding is enough to dither.  At omega = 1 both vanish.
   * What the scan did find is a step, not a point.  On 7 of 8 lines beta jumps by +0.13 to +0.34 between
     omega = 1.49 and 1.50 and is nearly flat on both sides (changes <= 0.11).  For example fp16 chi 0.7 gives
     -0.80 / -0.76 / -0.44 / -0.37 / -0.37 at 1.45 / 1.49 / 1.50 / 1.51 / 1.55.  On bf16 chi 1 the jump (+0.38) comes
     between 1.50 and 1.51.
   * The step coincides with the stored sigma reaching 0.5 (sigma = 0.51 at 1.49, 0.5 at 1.50).  The adaptive
     map in Sec. 5b tests this blind and finds that the steps sit at dyadic values of sigma, not only at binade
     edges.
   * omega = 0.5: the exact point lies on the steep edge described in Sec. 1 (d median +0.01, range -0.48 to
     +0.14).  Its bracket is small (0.02-0.12 against 0.09-0.16 at the neighbours), with no visible effect.
   * With this kick the OU amplitude D = s [omega(2-omega)]^-1/2 ~ (omega^0.6/(2 - omega))^1/2 is monotone in
     nu, close to (6 nu)^-1/2, and has no minimum at omega = 1.
   * On the same 128 runs, chi D (beta rms 0.299) and chi times the measured stationary amplitude m (0.305)
     collapse no better than chi/sqrt(nu) (0.313).  They fail below omega = 1 (0.31) and work above it (0.13).
     The constant-kick shape gets 0.184.
   * So the symmetric factor [omega(2-omega)]^-1/2 is not the ghost amplitude.  The free-mode dither explains
     the omega > 1 branch but not the return of decay below omega = 1.
5b. **Adaptive map of beta(omega): a sawtooth in sigma with teeth at sigma = k/4.**
   `results/kinetic_adaptive.{jsonl,md}`, `results/kinetic_adaptive_summary.json`, `results/kinetic_adaptive_split.json`,
   figure `results/fig_kinetic_adaptive.{pdf,png}`; host A tsp 90-106.
   * **Method.**
     * 8 lines (fp16 and bf16; chi0 = 0.7, 1, 1.4, 2), omega from 0.3 to 1.99, 400 runs per line (3200 in all).
       Protocol of `kinetic_points.jsonl`: `beta_one` reproduces its rows exactly.
     * Loss-based refinement as in `adaptive.Learner1D`, starting from 24 evenly spaced omega.  Each batch
       splits the 32 intervals per line with the largest loss, the segment length in the (omega, beta) plane
       with both axes scaled to their range.  The smallest interval is 1e-3.
     * Blind: no binade or dyadic value was seeded.
   * **Steps detected:** neighbours <= 3e-3 apart, abs(d beta) >= 0.1 and > 5 s.e.  There are 63 steps.
     * 8 of them sit where the stored sigma reaches 2^-n: 7 at sigma = 0.5 (every line except bf16 chi 1, where
       the jump of +0.07 is below 5 s.e.) and 1 at 0.25 (fp16 chi 0.7).  Against chance:
       * uniform placement of the same intervals predicts 0.60 hits (p < 5e-5);
       * the same test on all 2098 neighbour pairs closer than 3e-3 gives a base rate of 0.011 per pair, so
         8 of 63 has p = 6.5e-7.
     * Controls:
       * omega = tau binades (0.5, 1): 4 hits, 0.18 expected;
       * abs(1 - omega) = 2^-n: 11 hits, 1.6 expected;
       * nu = 2^n: 4 hits, 0.84 expected.
       Most of these hits are the omega = 0.5 edge (sigma = 1.5, nu = 1/2, tau = 2, abs(1 - omega) = 1/2 at
       once) or the dense abs(1 - omega) family near 1.
     * The other ~40 steps lie in the rough, partly stalled stretches (omega 0.3-0.9 and 1.0-1.3 for chi <= 1.4).
       There beta jumps between neighbours 1e-3 apart by 0.1-0.5 with both signs, at no listed value.
     * 19 of the 63 span a change of N, against 17 % of all close pairs.
   * **Every dyadic sigma on every line (exploratory here; confirmed below by a preregistered test).**  Jump of beta
     across each value, resolved when sampled points lie within 3e-3 on both sides:

     | sigma | resolved | median abs(jump) | jump > +0.05 | jump < -0.05 |
     |---|---|---|---|---|
     | 2^-n (1, 1/2, 1/4, ...) | 19 of 56 | 0.073 | 11 | 1 |
     | 3/4, 5/4, 3/2 | 16 of 24 | 0.195 | 16 | 0 |
     | odd k/8 | 16 of 48 | 0.100 | 6 | 4 |
     | odd k/16 | 28 of 104 | 0.023 | 2 | 7 |
     | random omega (control) | 918 | 0.022 | 150 (16 %) | 129 (14 %) |

     * At sigma = k/4 (omega = 0.5, 0.75, 1.0, 1.25, 1.5, 1.75) beta jumps up as omega increases (sigma falls
       through the value).  26 of the 27 resolved cases are positive, by 0.05 to 0.97 (median 0.19).  The one
       negative is sigma = 1 on fp16 chi 1.4, inside the rough stretch around omega = 1.  At 4-5-bit values
       beta behaves like at random positions.
     * At sigma = 1/4 the jump is clear in fp16 (+0.06 to +0.14, z 12-23 on all 4 lines).  In bf16 the boundary
       table shows abs(jump) <= 0.01 there.
     * Below 1/8 nothing is resolved above noise: beta is near 0 there, and the sampler did not refine.
   * **Kick split at the steps** (leave-one-out; the full table is in the md).  Where the stored sigma equals a
     short value the bracket kick drops:
     * sigma = 0.5: from 0.04-0.09 to exactly 0;
     * sigma = 0.25: 0.07 to 0.01;
     * sigma = 1.25: 0.09-0.18 to 0.03-0.08;
     * sigma = 1.5: 0.06-0.11 to 0.02-0.05.
     G_eq and the final rounding do not change.  But the jump is not set by the bracket size alone.  In bf16 the
     stored sigma stays at 1.5 over omega 0.4963-0.5032, and beta rises at both ends of that plateau (+0.20,
     +0.23 at chi 1.4), entering and leaving it.
   * **Between the teeth beta is not flat but drifts:** a sawtooth, clearest at chi = 1.4 and 2 in
     fp16 (figure).  Leave-one-out prediction rms:
     * piecewise constant in sigma binades: 0.05-0.27;
     * piecewise constant in nu binades: 0.06-0.23;
     * median of the 3 nearest neighbours: 0.01-0.11.
     So beta is smooth plus steps (plus roughness in the stalled stretches), not piecewise constant in binades.
   * **The collapse is not an envelope.**
     * The OU-form curve fitted to the earlier rows runs through the middle of the sawtooth at chi = 2 (rms
       0.07-0.08, about half the points on each side).
     * At chi <= 1.4 it misses by 0.20-0.30 rms, mainly the depth and shape of the stall windows and a
       second stall region at sigma > 1.5 (omega < 0.5).
     * The teeth (0.05-0.4) are part of the 0.26 scatter of ln chi* in Sec. 3.  A smooth variable can at best
       be a mean through this staircase.
   * **What the sampling could have missed:**
     * steps smaller than about 0.05, or below 3-5 replica s.e.;
     * any structure in fully stalled stretches (beta = -1 hides it, e.g. omega = 1 itself at chi <= 1, never
       sampled exactly);
     * steps in flat regions the loss never refined: spacing 9e-3 to 3.7e-2 near sigma <= 1/8 on several lines;
     * structure narrower than 1e-3 in omega, e.g. a plateau of one stored sigma value in fp16 (width ~5e-4
       near sigma = 1).
   * **Preregistered confirmation** (`notes/kinetic-prereg.md`, commit 82a0bf3, pushed before any run;
     `results/kinetic_prereg.{md,json}`, `results/kinetic_prereg_stencil.jsonl`,
     `results/kinetic_prereg_adaptive.jsonl`, figure `results/fig_kinetic_prereg.{pdf,png}`; host A tsp 107-113).
     * Setup: fresh lines chi0 = 0.85, 1.2, 1.7, 2.8 in both formats, with new seeds.  A fixed 7-point stencil
       outside the stored-sigma plateau at every tooth and control (1344 runs).  Jump = beta(b + 1e-3) -
       beta(a - 1e-3); a position is positive if jump > +0.05 and > 3 s.e.
     * Primary result, by the registered rule:

       | format | teeth positive | controls positive | p (Fisher) | verdict |
       |---|---|---|---|---|
       | fp16 | 19/21 (0.90) | 0/27 | 2e-11 | confirmed |
       | bf16 | 13/20 (0.65) | 0/29 | 3e-07 | partly confirmed |

     * **Overall: partly confirmed.**  bf16 misses the 0.75 bar on F_T.  Among its failures are all 3
       non-saturated sigma = 1/4 teeth, which were already null in the exploratory map.  Without them bf16 is 13/17 = 0.76,
       and with the 2e-3 points it is 0.76: both are side results, not used for the verdict.
     * Registered secondaries:
       * the jump falls with the number of significant bits of sigma (Spearman rho = -0.51,
         permutation p < 1e-4);
       * between teeth beta drifts downward in 38 of 52
         segments (binomial p = 0.0006): a sawtooth.
     * Exploratory, after unblinding:
       * The non-k/4 2- and 3-bit values (3/16, 3/8, 5/16, 7/16, 5/8, 7/8) are positive in 1 of 40, so the
         property is sigma (or omega) being a multiple of 1/4, not a short significand.
       * sigma = 1 never shows a tooth.  It is saturated on 6 of 8 lines and gives +0.04 / -0.00 where
         testable: omega = 1 is the isolated lock, not a tooth.
       * N changes do not make steps: 0 of 19 controls with an N change are positive.
6. **Two-stage model (no fitted exponent).**
   * Stage 1 (gradient -> G_neq): the stored diagonal is G = 3U at the crest (shifted int36 storage), its ulp
     is about 2 eps G, and |G_neq| = tau k G.  So G_neq carries tau k / (2 eps) = 18 to 87 ulp at every
     threshold, and stage 1 never limits.
   * Stage 2 (streaming -> momentum): exactly, chi = E + N per step (units eps J), with E = chi omega / sigma =
     k^2/(6 eps) carried by G_eq and N = 2 chi (1 - omega)/sigma carried by (1 - omega) G_neq.  For omega > 1
     they cancel (E ~ -N ~ chi/(6 nu)); for omega < 1 both are smaller than chi.
   * Croci-Giles applied to each pathway gives chi* = c sigma / max(omega, 2 abs(1 - omega)).  Its scatter is
     1.05, the worst of all.  It predicts more stall below omega = 1 (both increments < chi), the opposite of
     the data, and q = 1 above.
   * An earlier heuristic (the drift over the ghost memory time g^2 must exceed the ghost rms) gives chi g ~ s.
     It was dropped because it puts s in the numerator: larger kicks would mean more stall, against the
     Pi-noise injection of `mechanism-runs.md`.

## Verdict

* **Fails:** the derivation.  The two-stage rounding model gives the wrong sign below omega = 1.  The OU
  ghost dither with the measured kick reproduces the omega > 1 branch, i.e. q = 1/2, from the measured
  s ~ omega^0.8 and g, with no fitted exponent.  It fails below omega = 1, and it does not derive the step
  "chi D ~ const" itself, which stays empirical as in `sqrt-nu-theory.md`.
* **Works empirically:** a kinetic variable, chi [omega(2-omega)]^-1/2, places both branches on one curve with
  half the log scatter of chi/sqrt(nu).  It also separates nu from L through the omega = 1 pinning.  Its
  mechanism below omega = 1 is unknown; the dither reading is ruled out by the measured kicks.
* **New relative to the earlier notes:**
  * the all-omega comparison;
  * the measured omega dependence of the kick and why it kills the symmetric OU shape;
  * the E/N split of the decrement;
  * the NS check below omega = 1;
  * the omega = 1 pinning as the nu-vs-L separator;
  * the sawtooth of beta in sigma with teeth at sigma = k/4 (adaptive map, preregistered confirmation).

## Consequences for the manuscript

* Present q = 1/2 as the omega > 1 branch, not as a law in nu.  Over all omega no power of nu works
  (best q = 0.25, scatter 0.36).
* If one variable for both branches is wanted, use chi [omega(2-omega)]^-1/2 (threshold 1.03 fp16, 1.19 bf16)
  as an empirical collapse.  Do not call it the ghost amplitude below omega = 1.
* Add the omega = 1 pinning (centre scatter 0.07 in ln omega vs 0.62 in ln N) to the paragraph that says nu
  cannot be separated from L within one format.  It is a separation that does not need a second format.
* Say that omega < 1 is hydrodynamic: the fp64 rate is within 1.1 % of nu k^2 there.
* The kick "about one ulp per level with a weak dependence on sigma" (Sec. on mode statistics) should read
  s ~ 0.8 omega^0.8 ulp.
* beta(omega) at fixed chi is a sawtooth in sigma: upward teeth at sigma = 1/4, 1/2, 3/4, 5/4, 3/2 (0.05-1.1
  in beta) and a downward drift between them.  It is confirmed by a preregistered test in fp16 and partly in
  bf16 (no tooth at sigma = 1/4 in bf16; none at sigma = 1 in either format).  Any smooth threshold law is a
  mean through it; the manuscript should say so if it shows beta against omega.
* Remaining:
  * why multiples of 1/4 in sigma reset beta upwards (not 1/4 in bf16, not 1), and the drift between them;
  * what lifts the stall below omega = 1;
  * the narrow band around omega = 1;
  * the 1.16 format ratio;
  * U dependence of all of this (U = 1e-2 only here).
