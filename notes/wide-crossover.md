# Wide-fp16 crossover scan: the fp16 threshold is not a subnormal artefact

Question (third mock referee, major): at U = 1e-2 the fp16 u^2 terms are subnormal (|u| < 7.8e-3), and
subnormal velocities set the late fp16 omega = 1.5 lock (notes/lock-cause.md).  Are the fp16 threshold
chi*/sqrt(nu) (3.6 on Table I, 3.3 on the 60 shear configurations) and the format factor (bf16 / fp16
= 1.3 and 1.6) artefacts of the fp16 subnormal range?

## Runs

`scripts/wide_crossover.py`, host A, tsp, 18 workers, 162 rows, 0.05 core-h.  "Wide" fp16
(`lbmlp.fast.WIDE16`, previously only in `scripts/lock_cause.py`): 11-bit significand with the bf16
exponent range, so nothing is subnormal; it rounds exactly as fp16 wherever fp16 is normal
(`tests/test_wide.py`).  Kernel `theory_lab.Col(wide=True)`, BGK, RNE, shifted int36 storage.

Every fp16 configuration of both row sets runs twice from the same dithered fp16 initial state and
seed, in fp16 and in wide fp16, 16 replicas:

* Table I set: the 33 fp16 `series` rows (tag M, U = 0.01, beta over lambda t in [0.2, 1]) through
  `mechanism_runs.run`; the fp16 reruns equal `results/mechanism_runs.json` bit for bit (33 / 33);
* 60 shear configurations: the 48 fp16 configurations of `results/second_var.json` (0.3 <= chi <= 3,
  U = 0.0025 ... 0.04), NE = 2, windows as `second_var_runs.py`; the 40 that come from
  `second_var_runs.py` reproduce it to 4e-15 (same seed); 5 configurations that only `stagnation.py` /
  `replicas.py` ran get a new tag S, and the combined 32/48-replica records become 16 replicas.

bf16 rows of both sets are the committed ones.  Raw histories:
`<data-root>/wide_raw/wide_crossover.jsonl` (not committed).  Compact rows
`results/wide_crossover.json`, tables `results/wide_crossover.md`, fits `results/wide_crossover_fit.json`,
figure `results/fig_wide_crossover.{pdf,png}`.

## Result

q on the unrestricted grid (95 % interval), X0 = chi*/sqrt(nu) with q = 1/2 (16-84 % bootstrap over
configurations), F = X0(bf16) / X0(fp16-like), rms of the pooled crossover fit:

| row set | variant | q | rms at q | X0 | X0 bf16 | F | rms, q = 1/2 |
|---|---|---|---|---|---|---|---|
| Table I (33 + 21) | fp16 | 0.50 [0.45, 0.55] | 0.098 | 3.64 (3.36-3.86) | 4.83 | 1.33 (1.21-1.45) | 0.098 |
| | wide fp16 | 0.50 [0.45, 0.55] | 0.097 | 3.63 (3.36-3.85) | 4.83 | 1.33 (1.21-1.45) | 0.097 |
| 60 shear (48 + 12) | fp16, record | 0.45 [0.40, 0.50] | 0.113 | 3.27 (2.77-3.77) | 5.15 | 1.57 (1.34-1.89) | 0.115 |
| | fp16, rerun | 0.45 [0.40, 0.50] | 0.114 | 3.26 (2.78-3.73) | 5.15 | 1.58 (1.36-1.86) | 0.116 |
| | wide fp16 | 0.45 [0.40, 0.50] | 0.113 | 3.25 (2.81-3.69) | 5.15 | 1.59 (1.37-1.86) | 0.115 |

Paired beta (wide - fp16, replica by replica, fit window [0.2, 1]): Table I set mean +0.002, max |d|
0.019, none beyond 3 s.e. (largest 2.5); 60 set mean +0.002 (median +0.0005), max |d| 0.025, one of 48
beyond 3 s.e. (N = 32, omega = 1.8, U = 0.0071: -0.073 -> -0.057, 3.6 s.e.); corr(beta fp16, beta wide)
= 0.9997 and 0.9994.  The trajectories are not bit-identical (subnormal intermediates near the velocity
nodes appear at any U, and round-off chaos spreads the difference), so d is a fresh realisation of the
same statistics, not zero.  In the second e-fold (lambda t in [1, 2], 60 set) no configuration differs
by more than 3 s.e. either.

In fp16, 2-8 % of the nodes at N >= 24 and 12-23 % at N <= 16 carry a subnormal u_x already at lambda t = 0.2, and
u^2 < 2^-14 at every node for U <= 7.8e-3; wide fp16 removes both without moving beta.

## Conclusion

The fp16 threshold (X0 = 3.6 / 3.3), the exponent q = 0.50 / 0.45, the collapse rms and the format
factor (1.33 / 1.58) are the same without subnormals to within 0.02 in X0; they are set by the fp16
significand, not by its exponent range.  The subnormal velocities matter only for the late lock (several
e-folds, notes/lock-cause.md), not for the decay-rate bias in the first e-fold that defines chi*.

The format factor therefore stays unexplained, but "subnormal artefact" is excluded.  Formats differ
in eps_u and in exponent range; this scan removes the second difference and F does not change.
