# Lock cause (J1c): why every decay locks after 3–8 e-folds

Status: data and analysis.  Follows J1 of `notes/mechanism-runs.md` (every run above the threshold
locks after 3–8 e-folds at an amplitude ~2.5e-5).  Numbers: `results/lock_cause.md`
(`scripts/lock_cause_fit.py`), from the compact rows `results/lock_cause.json`
(`scripts/lock_cause.py --compact`).  Figure: `results/fig_lock_cause.{pdf,png}`
(`scripts/lock_cause_figure.py`).

Runs: `scripts/lock_cause.py`, host A, tsp, 18 workers, 118 rows (16 i.i.d. replicas each, new tag K),
14 e-folds, column shear wave, RNE, BGK, shifted storage.  Configurations are the four of J1b: bf16
omega = 1.5 N = 16 and omega = 1.9 N = 10, fp16 (populations x 2^10) omega = 1.5 N = 46 and
omega = 1.8 N = 43; U0 = 6.25e-4 ... 0.04.  CPU 0.53 core-h (tsp), most of it numba compilation in
18 fresh workers after a cache invalidation; the stepping is ~0.15 core-h.  Raw rows with amplitude
and diagnostic histories: `<data-root>/lock_raw/lock_cause.jsonl` (58 MB, not committed).

Kernel `run_lc` is the BGK sequence of `theory_lab.run_col` (bit-identical, `--selftest`) with
switches: `quad` (0 as is; 1 linear equilibrium; 2 u^2 terms in fp64, one rounding of P), `pifix`
(Pi-only noise of fixed absolute std, in ulp of the crest diagonal at u = 2.5e-5), `demass` (mean mass
offset removed every step), `wide` (fp16 significand, bf16 exponent range), and late switches at
e-fold e: `lin@e` (linear equilibrium from e on), `x0.25@e` / `x4@e` (the state multiplied by 2^-2 /
2^2, exact).  Onset: per replica, the first half-e-fold window with beta < -0.5 after which the mean
beta stays < -0.5; u_lock = that replica's mode amplitude there (crest u_x, measured, not U0 e^-t).
Diagnostics per sample in ulp of the crest diagonal: g, the change of f_eq by the u^2 terms
(feq(quad 0) - feq(quad 1)), the mean mass offset, the fraction of subnormal |u_x|.

## The fact that frames the result

Shifted storage stores deviations, R = 36 * 2^s + m rounds to 36 * 2^s and rho to 2^s once the mass
deviation is small, and every other operation is a product, sum or quotient of stored values with
constants.  The round-off map therefore commutes with multiplication of the state by a power of two
(F(2f) = 2 F(f)) except for two things: (i) the u^2 terms of f_eq, and (ii) values that leave the
normal range.  (i) The u^2 terms stop changing f_eq once round(4.5 c + 3) = 3, i.e. |u| < U_q =
ulp(3) / 9 = (4/9) eps_u: 2.2e-4 (fp16), 1.7e-3 (bf16).  (ii) In fp16 the scale 2^10 keeps the
populations normal but not the velocity u = J / R, which is subnormal below U_sub = 2^-14 = 6.1e-5.
Below these amplitudes the dynamics cannot know the absolute amplitude.

Checked by exact rescaling at U0 = 0.01:

| config | base | x0.25@4 | x4@4 |
|---|---|---|---|
| bf16 omega = 1.5 | 5.50 / 5.6e-5 | 5.75 / 1.2e-5 | 5.50 / 2.1e-4 |
| bf16 omega = 1.9 | 4.75 / 1.7e-4 | 5.00 / 3.1e-5 | 4.75 / 3.3e-4 |
| fp16 omega = 1.5, wide | 7.50 / 9.1e-6 | 7.50 / 2.3e-6 | 7.50 / 3.0e-5 |
| fp16 omega = 1.5, normal range | 6.25 / 2.8e-5 | 4.50 / 3.1e-5 | 7.50 / 3.7e-5 |

(onset in e-folds / u_lock).  In bf16 and in fp16 without subnormals the onset does not move and
u_lock moves by the factor: the late dynamics is scale-free.  In fp16 with its real exponent range
the lock stays at ~3e-5 whatever the rescale: the absolute scale is U_sub.  Rescaling at e-fold 2
in fp16-wide (|u| = 1.4e-3 > U_q) does move the onset (7.50 -> 6.25): there the u^2 terms still act.

## Verdicts

**H1 (u^2-term kicks vanish, g collapses, the mode locks at u_lock ~ sqrt(eps_u * scale)) — rejected
as stated; the u^2 terms matter only early.**

* g does not drop before the lock: g(onset - 0.5) / g(onset - 2) = 1.25 [1.02, 1.53] over 22 rows.
* The u^2 terms leave f_eq 2–4 e-folds before the lock (bf16 omega = 1.5, U0 = 0.01: fraction of f_eq
  changed 0.81 at e-fold 0, 0.006 at 3, 0.0004 at 5; onset 5.5).
* Switching them off late changes nothing: lin@2 ... lin@5 give onsets within 0.25 of base at
  bf16 / fp16 omega = 1.5 and within 0.5 at bf16 omega = 1.9 (except lin@2: -0.5).  At fp16 omega =
  1.8 lin@e locks 0.5–1.25 e-folds earlier: there the free-mode velocity noise (max|u| 3–6e-4 at the
  onset) keeps |u| above U_q and the u^2 terms active until the lock.
* (a) u^2 terms in fp64: onset earlier in bf16 by 0.7 / 2.7 e-folds (omega = 1.5, U0 = 0.01 / 0.04)
  and 0.5 (omega = 1.9); in fp16 -0.25 ... +1.0 (later, if anything).  No full stall.
* (b) Pi-only noise of fixed amplitude 1 / 4 ulp (at u = 2.5e-5): the lock stays; the onset moves
  by 0 ... +1.25 e-folds and u_lock drops by up to 3x.  (Pi-only noise of 8 ulp also failed to lift
  a stall in Run 1 of `mechanism-runs.md`, so this is weaker evidence than the switches.)
* The predicted amplitudes are far off: sqrt(eps_u * 2^s) = 0.71 (fp16), 0.062 (bf16); even U_q
  itself (2.2e-4, 1.7e-3) is 1–300x above the measured u_lock.
* What is right in H1: the u^2 terms are what keeps the early decay alive.  The linear equilibrium
  locks within 0.5–2 e-folds in all four configurations (u_lock proportional to U0, slope 1.0–1.1),
  and bf16 runs that start below U_q (U0 = 6.25e-4) lock as early (onset 2.0 at omega = 1.5,
  0.5 at omega = 1.9).

**H2 (linear-part kicks dominate; lock from something else) — supported for the kicks; the
"something else" is capture by the deterministic round-off map, not a fixed ulp count.**

* Late kicks come from the linear part entirely: g = 1.6–2.4 ulp (omega = 1.5) with the u^2 terms
  changing < 0.1 % of f_eq.
* A fixed number of ulp of the stored deviation cannot be the trigger in the scale-free regime (the
  ulp count is invariant under the rescaling, and the rescaling leaves the onset unchanged).
* The locked state is an exact cycle: after 14 e-folds 15/16 replicas of bf16 omega = 1.5 repeat
  bit for bit with periods 2–12 steps (linear equilibrium: 16/16, period N = 16; fp16 omega = 1.5
  wide: 8/16, periods 8–32).  At omega >= 1.8 no cycle within 4096 steps: the mode amplitude wanders
  at the level of the free-mode noise.  A periodic flip has a large g but does not dither the
  rounding, which is why g stays high through the lock (as the frozen two-point dither of
  `theory_scalar.py`, `sqrt-nu-theory.md` §5).

**H3 (other) — two findings.**

* fp16: subnormal velocities set the lock amplitude.  fp16-wide locks later (onset 6.25 -> 7.5 at
  U0 = 0.01) and lower (2.8e-5 -> 9.1e-6); d ln u_lock / d ln U0 goes from 0.08 to 0.62; the
  normal-range runs lock at 0.38–0.81 U_sub (2.3–5.0e-5) for all U0 at omega = 1.5.  The "2^10 scale,
  subnormal-free" fp16 runs of J1 had subnormal velocities from |u| < 6.1e-5 on.
* The mean mass offset is not the trigger (confirms J1).  Removing it every step leaves the lock
  (fp16: onsets -0.5 ... +1.5) and in bf16 brings it earlier (omega = 1.5, U0 = 0.0025: 6.5 -> 3.0;
  omega = 1.9: 4.75 -> 3.25 at U0 = 0.01): the offset acts as a weak extra dither, not a background.

## Lock amplitude: predicted against measured

Picture: while |u| > U_q the u^2 terms perturb the roundings in an amplitude-dependent, aperiodic way
and the decay follows the chi g criterion.  Below U_q (and, in fp16, above U_sub) the map is
scale-free; the mode decays a further Delta e-folds on the self-sustained linear kicks until the
trajectory is caught in a cycle or reaches the free-mode noise.  In fp16 the subnormal range ends
the scale-free stretch first.

    fp16 (normal range):     u_lock ~ 0.5 U_sub = 0.5 * 2^-14 ~ 3e-5
    bf16 (no subnormals):    u_lock ~ U_q e^-Delta = (4/9) eps_u e^-Delta,  Delta ~ 2–5

| set | rows | measured u_lock, median [range] | prediction |
|---|---|---|---|
| fp16 normal range, omega = 1.5 (base, demass) | 8 | 3.2e-5 [2.3e-5, 5.0e-5] | 0.5 U_sub = 3.1e-5 |
| fp16 normal range, omega = 1.8 | 8 | 8e-5 [2.3e-5, 3.2e-4] | U_sub e^0...e^-1 (partly stalled from t = 0) |
| bf16 and fp16-wide, U0 >= 2 U_q | 16 | 7.6e-5 [2.8e-6, 9.5e-4]; Delta 3.1 [1.0, 4.9] | U_q e^-3: 8.5e-5 (bf16), 1.1e-5 (fp16-wide) |
| bf16, U0 < U_q | 4 | 9.5e-5 ... 5.1e-4, onset 0.5–2.25 | early lock as for the linear equilibrium |

d ln u_lock / d ln U0 over U0 = 6.25e-4 ... 0.04: fp16 omega = 1.5 0.08, bf16 0.14 / -0.02, fp16
omega = 1.8 0.59 (J1b: 0.28).  The common "2.5e-5" of J1 was a coincidence of 0.5 U_sub (fp16) and
U_q e^-3 (bf16) seen through integer-e-fold onsets and the nominal amplitude U0 e^-onset.  Delta is
not predicted; it grows when the u^2 phase is short (fp16-wide: 2.3 at U0 = 0.04, 4.9 at 6.25e-4),
and it is broad across replicas (bf16 omega = 1.5, U0 = 0.0025: onsets 4.5–10).

## Suggested wording for the paper

"Persistence above the threshold is transient.  With shifted storage, the round-off map commutes
with multiplication of the state by powers of two once the u^2 terms of the equilibrium drop below
the rounding of 3 + 4.5 c (|u| < (4/9) eps_u), and, in fp16, while velocities stay normal
(|u| > 2^-14).  In this scale-free regime the mode decays for a further two to five e-folds and then
locks; at omega = 1.5 the locked state is an exact cycle of period 2–12 steps.  The lock amplitude
is therefore set by the format (about 2^-15 in fp16, about e^-3 (4/9) eps_u in bf16), not by the
initial amplitude.  The u^2 terms are what delays the lock: with the linear equilibrium the mode
locks within two e-folds."

## Remaining

* Delta is measured, not derived (a cycle-capture time of a finite deterministic map).
* fp16 omega = 1.8 (chi_h = 0.8, partly stalled from t = 0) does not separate the two scales cleanly.
* lin@e was not run in fp16-wide; the fp16 lin@e rows are bounded by U_sub.
