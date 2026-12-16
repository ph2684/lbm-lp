# v20 stage 0: every sentence about the mean loss in v19 (69478da) against the records

Rows refer to `notes/v20-loss-records.md` (pooled section unless a block is named). "Fixed in a2b3bf6" means the v20
corrections commit; "stage 3" means the registered runs decide.

| v19 sentence (short) | rests on | contradicted by | v20 |
|---|---|---|---|
| Abstract: both schemes lose amplitude, the 16-bit scheme more; the loss is of second order in u | v15.1 H (24 × 24, 0.0203, across, 7–10 bits) | the fit has χ² 5.4 on 2; over 8–10 bits the slope is 1.74 ± 0.14 | "close to second order at one condition"; fixed in a2b3bf6 |
| Abstract: in binary16 the loss is consistent with its predicted size | v17 N FP16 38 × 38 across, 0.027 ± 0.014 % | z = 1.9: equally consistent with other orders | "not resolved beyond two standard errors"; fixed |
| Intro: an effect of second order that grows as the viscosity falls, largest in BF16 | as above; v15.1 B, H, v17 N | – (order: as above) | qualified; fixed |
| Sec. IV: of second order, exponent 2.01 ± 0.07 over 7–10 bits | v15.1 H (modulus estimator) | χ², subset, as above | real-part fit 2.03 ± 0.07, χ², 8–10-bit subset; fixed |
| Sec. IV: at 0.050 resolved singly only along x; at rest and across neither singly nor pooled (0.08 ± 0.03 %, z 2.6) | v15.1 A (32 replicas) only | across: v15.1 H 0.215 ± 0.049 (z 4.4), v15.2 S 0.297 ± 0.042 (z 7.1); pooled 24 × 24 0.25 ± 0.03 (z 8.3), 66 × 66 z 3.9 | resolved across and along, not at rest; fixed |
| Sec. IV: 1.0–1.9 % at 0.020 and 5.4–6.2 % at 0.010, two-point slopes −2.3 and −1.8 | v15.1 B, v17 N | v15.1 H gives four viscosities on 24 × 24: −1.77 ± 0.09 (χ² 3.5 on 2); the 0.010 point lies above this trend (5.4 % against 3.6 % extrapolated; χ² 15.6 on 3 with it) | four-viscosity exponent and the 38 × 38 slope; whether the 24 × 24, 0.010 values stay: stage 3 (U check) |
| Sec. IV: at 0.010 it carries 0.88–0.94 of the squared mode error | v17 N | – (24 × 24 part: stage 3) | stage 3 |
| Sec. IV: over 13 resolved conditions the mixed-precision scheme loses up to 0.63 times as much | v15.1 A, B, v17 N (one record each) | pooling per condition changes the set: 16 conditions, at most 0.80, median 0.28 | fixed |
| Sec. IV: mode error 1.4–2.4 and 3.4–4.2 times the mixed-precision value | v15.1 B, v17 N | – (24 × 24, 0.010: stage 3) | stage 3 |
| Sec. IV: grows with N at 0.0203 across (+0.47 ± 0.15); at rest stays at 0.37–0.43 % | v15.1 B, v17 N | – | unchanged |
| Sec. IV: along x gives 2.15 ± 0.41 / 1.19 ± 0.10 times the loss across | v17 N5 | – (0.010 part: stage 3) | unchanged |
| Sec. IV: along x at 0.050, 0.34–0.82 % over N = 24–96, N^0.8 | v15.2 S with v15.1 A | – | unchanged |
| Sec. IV: at U = 0.02 the relative loss is 2.2 times that at U = 0.08 | v17 U | v15.1 H gives U = 0.04: 1.47 times (consistent trend) | unchanged |
| Sec. IV: no loss on 1 × 24 nodes, none of 12 means beyond 1.8 s.e. | v17 L (real part) | – (pooled gain −0.06 ± 0.03 %, z 2.1, reported in v19 notes) | unchanged |
| Sec. IV: FP16 0.027 ± 0.014 % consistent with 0.026 % | v17 N | – (not a test of the order) | "not resolved beyond two standard errors"; fixed |
| Sec. IV: shares 0.40 and 0.76 of the sums, neither group alone | v17 G (split group mask) | v15.1 G uses another mask numbering; its 33 equals v17 97 and they agree (χ² 0.1 on 1) | unchanged |
| Sec. IV: synthetic noise gives 1.33–1.36 times K e_f² | v15.2 Q | – | unchanged |
| Sec. IV: the mixed-precision scheme loses 0.18 times as much against 0.33 predicted, so the law does not carry over | v15.1 B mixed (z 1.2) | v15.1 G mixed at the same condition 0.327 ± 0.093 (z 3.5); pooled ratio 0.28 ± 0.08, consistent with 0.33 | argument replaced: the law holds between the schemes there but not at 0.010 (L/e_f² 2.3–2.6 times); mechanism: stage 3 |
| Sec. IV: the mechanism is not established | the 0.18/0.33 argument | see the row above | stage 3 (stress test) |
| TG: pooled BF16 loss 0.06 ± 0.02 % (z 3.1) against 0.02 ± 0.02 % | v18 | – | unchanged |
| Fig. 5(b): v15.1 A/B, v17 N, one record per point | | pooled records differ at 0.050 (across) and add 0.014, 0.030 (v15.1 H) | pooled points, four-viscosity guide; fixed |
| Discussion: nearly as the mixed-precision scheme, except more loss | | at 0.010 the loss dominates (3.4–4.2 times the mode error) | restricted to 0.050 and FP16 at 0.020; fixed |
| Conclusion: loss of second order; FP16 consistent with that order | as above | as above | fixed |
