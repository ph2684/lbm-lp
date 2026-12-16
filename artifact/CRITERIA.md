# Criteria for "reproduced"

Written and pushed before any rerun. They apply as written. If anything fails, the paper and the committed records stay as they are. The difference is documented in REPRODUCTION.md, its cause is investigated, and the decision goes back to the authors.

## Scope

- The runs are those of `artifact/manifest.json`: 2422 entries in 14 groups, 191 recorded core-hours.
  - They are the records that the 272 macros used in `paper/main.tex` (not in this public snapshot) and the 5 figures read.
  - They also include the prediction and one-step files those records need.
- The original drivers in `scripts/` rerun them at the commit of this artifact, with the seeds of the original runs. A seed is derived from each record's spec.
- No independent-seed runs are made.

## Criteria

**R1. Records.** Every manifest record is rerun, and its JSON object equals the committed record once the field `seconds` (the run time) is removed from both.
- Equal means every number as the record stores it (the repr of a binary64), every list, every spec field and every key.
- This also applies, key by key, to the prediction files:
  - `sr_law_predict.json.gz`
  - `v11_pred_K1.json`
  - `v13d_pred.jsonl`
  - `v13d_cand.jsonl`
  - `v13s_pred.jsonl`
- The whole files `v12_momentum.json`, `v13_momentum.json` and `v15_2_sums.json` must equal the committed ones as parsed JSON, without `seconds`.

**R2. Analyses.** The analyses are regenerated from the committed record files, with every rerun record substituted under its key. The 28 result files that the numbers and figure scripts read must then be byte-identical to the committed ones, apart from line endings.

**R3. Numbers.** The 9 numbers scripts (`paper/scripts/v13..v20_numbers.py`) run on the regenerated results. Every macro used in the paper must equal its committed value, as the string that `\newcommand` holds. Other macros of those files are reported but are not part of the verdict.

**R4. Figures.** The figure scripts (`v18_figures.py`, `v13_figures.py`, `v16_figures.py`) run on the regenerated results and on a pristine copy of the commit. Their plotted data must be equal, as dumped by `artifact/figdata.py`: lines, markers, error bars, bars, axis limits and text, with every float.

**R5. Literal constants.** `artifact/checks.py` checks every macro that a numbers script writes as a literal against the run specs it describes, and recomputes \vwCf. All of the following checks must pass:

| Macros | Checked against |
|---|---|
| \vyNa, \vyNb | the lattices of v15_1_mass block B |
| \vyUo, \vyFlowHi | U and the largest mean flow of v15_1_runs |
| \vuReps | the replicas of v16 block L on 1×N |
| \vuWn | the lattice of v16 block W |
| \vxUcoll | U of the one-step momentum design |
| \vxomtop | the largest ω of sr_law WP2 |
| \vxtSom, \vxtPom, \vxtPomhi | the ω of the RtN threshold scans of v11 K1r |
| \vpChiRule, \vpOm*x | the exact 2−ω of the pooled records |
| \vqUkd | the `ukd` of the v19 record |

\vwCf (0.43) is recomputed as e_field/(ε ν^(−1/2)) at the corrected BF16 38×38 rest condition of v14 block Vb. It must round, as the paper prints it (two decimals), to 0.43.

**R6. Design input.** `artifact/t3_points.py` rebuilds `results/v13d_T3_points.json` from the driver's candidate grid. The result must equal the committed file as parsed JSON.

## A named test

The v11 K1 records predate commit d4563be, the TwoSum/RZ fix of the kernel `_colx`. The commit states that RNE and SR draws are unchanged by it.

- The K1 rerun is the test of that statement: 666 RtN records of block K1r and 63 SR records of block K1c, under R1.
- A mismatch there is reported as a failure of that statement, not explained away.

## Verdict

- **"Reproduced"**: R1 to R6 all hold.
- **Partial**: otherwise. Each failure is listed with the record keys or macros involved and the first difference.

## Not rerun (taken as committed)

The records of the analysis inputs that the paper's numbers do not read are taken as committed. Rerunning every analysis input in full would take about 250 h instead of 191 h. These records are:

- the records of manifest files outside the selection rules of `artifact/make_manifest.py`;
- every record file that the analyses read but the manifest does not list.

The groups are listed in `artifact/README.md`.

## Revision after the first rerun (2026-11-24)

The text above is the criteria as written before the first rerun; it is left unchanged. After that rerun (REPRODUCTION.md, first result) the authors made one change and one rule.

- **The change.** In R2, a JSON result file also counts as identical when it equals the committed one after the run-time fields `seconds` and `core_h` are removed from both. R1 already removes `seconds` from the records. Some analyses copy the run time of the records into their outputs, so a rerun can never reproduce those fields; under the original R2, 7 of the 16 different files differed only there.
- **The rule.** From now on, the committed result files are produced on the Linux run host only. The Windows PC builds the LaTeX and renders the figures. The first rerun found results produced on the PC that differ from the run host's at the level of the last bits.
