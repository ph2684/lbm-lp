# v13 square: results against the registration

> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here (`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at 2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; `notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md` (not in this public snapshot)). Every other row is unaffected.


Registration `notes/v13-square-prereg.md` (dd7c18e, pushed before any run; predictions `results/v13s_pred.jsonl`
frozen there). Runs `results/v13s_runs.jsonl.gz` (20 runs, salt `sq13`), analysis `scripts/v13_square.py analyse` →
`results/v13s.md` (per-run table) and `results/v13s.json`. Shared host, CPU only, one tsp job, `nice -n 19`, 8 workers;
measured 11.2 core-h for the runs (estimate 14.0, cap 40), wall 1.6 h. No deviation beyond the one registered
(16 replicas at the 66 × 66 cells).

## Verdicts

| ID | criterion | result | verdict |
|---|---|---|---|
| S1 | r in [1/1.5, 1.5] at ≥ 4 of 5 cells, each of proj/bgk, irb/bgk, std/l4 | proj 4/5 (0.63–1.23; the miss is FP16, 0.63), irb 5/5 (0.97–1.08), std/l4 5/5 (0.95–1.29) | pass |
| S2 | std/bgk r in [1/1.5, 1.6] at ≥ 4 of 5 | 5/5 (1.18–1.54), geometric mean 1.33 (expected ≈ 1.3) | pass |
| S3 | D / floor in [0.6, 1.6] at ≥ 80 % of 35 snapshots, proj and irb | proj 35/35 (0.87–1.23), irb 35/35 (0.82–1.17) | pass |
| S4 | prediction ratios: U within 25 % of 4, eps within 25 % of 1/8 | U 4.04 (both), eps 0.124 (proj), 0.123 (irb) | pass |
| F | any non-std collision outside [1/2, 2] at ≥ 3 cells | none outside [1/2, 2] at any cell | not fired |

So the registered case "S1 passes" applies: the walk of the mean flow (Sec. III C) with the square-lattice numbers in the abstract and III C, and
K16 becomes "registered on square lattices: BF16 at two amplitudes, FP16 at one, four collisions".

## Pooled numbers (BF16, U = 0.08, N = 24, 38, 66, omega 1.95–1.98)

- theta_rms after one decay time: increment collisions (proj, irb) 0.034–0.090 rad, displacement 0.20–0.73 lattice
  spacings, rms error 4–10 % of the amplitude; standard BGK 0.15–0.50 rad, 0.9–2.9 spacings, 22–56 %; phase 47–87 %
  of the error energy at U = 0.08, 8–13 % at U = 0.02.
- standard BGK sits 4.4–5.9 times the floor theta (its D is above the floor, as on N_x = 1).
- TRT at Lambda = 1/4 sits 0.9–2.2 times the floor theta: 0.9–1.5 at omega ≈ 1.95, 2.2 at 24 × 24, omega
  1.98 (r = 1.14 there, so the law with its own D holds; its D is above the floor because the mass write-back with
  weight omega remains, Sec. III B). The manuscript therefore no longer puts TRT with the increment collisions in
  "what remains is the floor".
- FP16 against BF16 at 66 × 66: 7–15 times smaller (non-standard collisions; the law says 8 by eps_u; the projected
  FP16 cell is the S1 miss, measured 0.63 of its prediction).
- theta_walk (phase from the integrated mean flow) equals theta within 2 % except BF16 38², U 0.02 (BGK 0.84, others
  0.95–1.03); mean beta_mod within 1 sd of 0 except BGK at 24² (0.05 ± 0.11).

## Effect on v13

Abstract: square numbers \vxYinc = 0.20–0.73 (increment collisions) and \vxYstd = 0.9–2.9 (BGK). III C: "at 14 of 15
on square lattices", ranges above, TRT factor in one sentence. Discussion: TRT dropped from the floor clause.
Conclusion unchanged. Table I (App. B): row "square lattices", 5 criteria, none failed.
