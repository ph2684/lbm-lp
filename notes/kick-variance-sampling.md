# How the single-step kick variances kappa and D are sampled

The manuscript (Sec. II D) says only that kappa and D are variances over a few hundred repeated single SR steps from
states along the double-precision trajectory, with nothing fitted. This file is the procedure, per block, as the code
does it. Moved here from Appendix A of the v14 draft, and corrected against the code where that paragraph was loose.

## Common to every block

1. Run the scheme in double precision (fp64) from the exact initial state, with the rounded constants of the format,
   to a snapshot time.
2. Round that state once to the 16-bit format by SR (`lbmlp.steady.dither`): a stored state S.
3. From S take one step in fp64 (the reference step) and M independent steps with SR in the configuration under test
   (fully 16-bit, or FP32 arithmetic followed by one SR store). The kick is the SR step minus the reference step.
4. The variance over the M draws (ddof = 1) is the kick variance at that snapshot:
   - **D**: variance of the kick of the total cross-momentum J_y = sum over nodes and populations of c_iy F_i, in
     units of eps^2 (eps = unit roundoff of the format).
   - **kappa**: variance of the kick of the relative amplitude of the wave, in units of eps^2 / (N_x N_y).
5. Nothing is fitted. Predictions were written to files before the runs they are compared with (the registrations of
   each block).

Snapshot times are given as lambda t, in decay times of the wave (lambda = nu k^2).

## kappa on 1 × N_y (variance law, Sec. III A; Fig. 1(b))

- `scripts/sr_law.py` (`sample_kicks`, `predict_point`) and `scripts/counterexamples.py` (`sample_q`, `window_pred`);
  collisions of v11 and v13 through `scripts/v11_controls.py` and `scripts/v13_mrt.py` (`pred_one`).
- M = 512 draws at each of three snapshots, lambda t = 0.2, 0.6, 1.0 (the ends and the middle of the window in which
  the decay rate is fitted).
- Projection: the kick is projected on the shear wave with the left eigenvector of the exact linearised step
  (`Model.shear_k` of `scripts/sr_law.py`), applied to the part of the kick that is odd in x-velocity after streaming,
  and divided by the amplitude.
- Use: for the law of the scatter of the decay rate, q(s) is interpolated linearly in time between the three
  snapshots and summed (`window_pred`); the ranges quoted in the text and the points of Fig. 1(b) are the mean of the
  three snapshot values (`kappa_pred`).

## D on 1 × N_y (walk law, Sec. III C; Fig. 2(b), circles)

- `scripts/v13_drift.py` (`sample_d`, `predict_one`); predictions `results/v13d_pred.jsonl`, `results/v13d_cand.jsonl`.
- M = 512 draws at each of seven snapshots, lambda t = 0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0. (The appendix of the v14 draft
  said 256; 256 is the number on N × N below.)
- Use: D(s) is interpolated linearly in lambda t between the snapshots and inserted in
  Var theta(t) = (k eps / 36 N_x N_y)^2 sum_{s ≤ t} D(s) (t − s + 1)^2.
- The same routine with only one group of operations rounded gives the decomposition of v13d L5.

## D on N × N, v13 (walk law on N × N; Fig. 2(b), stars)

- `scripts/v13_square.py` (`sample_D`, `predict_one`); predictions `results/v13s_pred.jsonl`.
- One stored state per snapshot, M = 256 draws, seven snapshots lambda t = 0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0; linear
  interpolation as above. The store floor of the same states (sum of c_iy^2 ulp(F_i)^2 / 6) is recorded beside D.

## kappa and D on N × N, v14 (the control against the fully 16-bit scheme, Sec. III B)

- `scripts/v14_highomega.py` (`vc_one`, `kick_stats`); records `results/v14V_kicks.jsonl.gz`. Blocks P and R use
  `kick_var`, `kick_var_p` of the same file in the same way.
- Eight stored states per snapshot (the eight replicas of the dither), M = 64 draws from each; the variance is taken
  per state and averaged over the eight. Four snapshots, lambda t = 0, 0.2, 0.6, 1.0.
- kappa here is the variance of the real part of the relative change of the wave's Fourier coefficient (the modulus);
  the imaginary part (the phase) is recorded as `kappa_phase`. No eigenvector projection.
- Block R samples D from states of the 16-bit run itself (not of the fp64 trajectory) to follow its growth along the
  trajectory.

## Single steps from the initial state (Fig. 1(a); the TRT numbers of Sec. III B)

- Total momentum per step, v12 and v13: `scripts/v12_checks.py`, `results/v12_momentum.json`,
  `results/v13_momentum.json`: 1 × 32, U = 0.01, one SR step from the SR-rounded initial state, 1024 replicas; rms
  change of the total momentum along the wave velocity and of the total mass, in eps.
- Block W: `scripts/v14_highomega.py` (`wa_one`), `results/v14W_single.jsonl.gz`: 1 × 32, U = 0.01, 16 stored initial
  states, M = 128 draws each, against one fp64 step; rms changes of the total mass and of both momentum components
  (eps), and kappa as in the v14 block above.

## 2 − omega ≤ 2e-3 (probes and block W part e)

`sample_D` of `scripts/v14_highomega.py` takes two consecutive steps per snapshot (both parities of the period-2
oscillation of the non-equilibrium part near omega = 2), M = 256, at 0, 1, 3, 10, 30, 100 flow-through times.
