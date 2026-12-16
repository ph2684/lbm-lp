# Reproduction: what the rerun found

The criteria of [CRITERIA.md](CRITERIA.md) were pushed on 2026-11-21 at 12:28 JST (f280d2f), before the rerun.
- **First result** (2026-11-23): the criteria applied as written, **Partial**.
- **Second result** (2026-11-24): after the authors adopted the run host's outputs and revised R2 (CRITERIA.md, "Revision after the first rerun"), **all of R1–R6 hold**.

## Second result (2026-11-24): R1–R6 hold under the revised criteria

**What it shows, and what it does not.**
- The simulations were not rerun a second time.
- The adopted files come from the first rerun and from analyses run on the run host. Their agreement with the first rerun therefore holds by construction.
- The new evidence is a second analysis pass: a fresh clone of the new commit, analysed on the run host, reproduces every committed analysis file byte for byte.

**What was adopted.** Commit 0e52138 replaces committed files by the run host's outputs; no macro changes.

| Class | Files |
|---|---|
| Records from the first rerun | `sr_law_predict.json.gz` (the rerun file, 268 predictions); `v13d_runs.jsonl.gz` (the 36 T4 records; the other records stay as committed, run times included) |
| Analysis files the paper reads (11) | analysis host: sr_law_wp2, v15_1_mass, v15_1_review_check, v16, v16_stage1, v20, v20_inventory; row order: v13c.json, v13d_T4.md; older than its script: v11_K1.json; last digit: v13d.json |
| Other analysis outputs (14) | sr_law_wp1.json and .md, sr_law_wp2.md, v13c_A.md, v15_1_review_check.md, v16.md; six diagnostic PNGs (fig_v13c_A, fig_v13c_G, fig_v13d_T1–T4); `paper/data/v13_numbers.json` and `v15_1_numbers.json` (the macro files are unchanged) |

- **How they were made.** On the run host, from a fresh clone at fa91421, with the committed records and the two record files above, the 25 analyses and 9 numbers scripts were run (job 206).
- **The run-time class.** The seven files whose only difference was run time (v14M, v14P, v14U, v14V, v15_1, v15_1_mass, v16) are not replaced for that reason: made from the committed records, their run-time fields equal the committed ones. v15_1_mass and v16 are replaced for the analysis host.
- **Macros.** None of the 617 macros changes, used (273) or unused. \vuCoreh keeps 9.4, because the run times are the committed ones.
- **Not replaced.** Eight Markdown outputs carry a note added by hand after they were generated: v13c_B, v13c_D, v13c_G, v13d_L5, v13d_T1, v14M, v14P and v14U. Regenerating them drops the note, and in v13c_B swaps two rows that tie on the sort key. No number in them differs, and the paper reads none of them.
- **Row order.** `scripts/v13_counter_analysis.py` now sorts block A with U and the record key as the last keys (fa91421). Before, two pairs of rows tied, and their order followed the order of the records file.

**The second analysis pass.** Job 207, 2026-11-24 10:00 to 10:03 JST (202 s), on the run host. It used a fresh clone at 0e52138 and ran `reproduce.sh final`, which regenerates from the committed records with nothing substituted.

| Criterion | Result |
|---|---|
| R1 records | **holds**: the first rerun's records against 0e52138, 2 425 of 2 425 identical (2 422 records, 3 whole files). This holds by construction. |
| R2 analyses | **holds**: 28 of 28 result files byte-identical; none needed the exclusion of run-time fields |
| R3 numbers | **holds**: 0 of 617 macros differ. The paper uses 273 of them since 0ae6b74; the two added there, \vvZpairBmax and \vvZpairHN, are among the identical ones. |
| R4 figures | **holds**: the plotted data of all three figure scripts are identical |
| R5 literal constants | **holds**: all checks pass; \vwCf recomputes to 0.4323 |
| R6 design input | **holds**: 42 of 42 points identical |

**Figures.** The ten figure PDFs were rerendered on the Windows PC from the adopted results (83a0922).
- **Plotted data, against the old results:** equal for every figure except two:
  - fig_v18_square: 15 floats, at most 4.4e-14 relative;
  - fig_v13_iv: the same points in another order.
- **Decoded PDF objects, against the old PDFs:**
  - eight PDFs are equal apart from `/CreationDate` and the font subset tags;
  - fig_v18_square is also equal, because its 15 floats agree to the precision the PDF stores;
  - fig_v13_iv differs in its content stream only, which holds the same 1 434 lines in another order.
- **The paper:** it builds to 12 pages with identical text. Its PDF differs from the build before in the date only, because the five figures it uses are unchanged in content.

## First result (2026-11-23): Partial under the original criteria

This section reports the first rerun against the commit as it then was. The causes it names led to the adoption above.

**Verdict: Partial.**
- R3, R5 and R6 hold.
- R1, R2 and R4 fail.
- No macro used in the paper changed: all 271 equal their committed values.
- No failure comes from a simulation. Every failing record and file was traced to one of these causes:
  - the platform build of the numerical libraries;
  - a record layout that changed after the runs;
  - the order of rows;
  - run-time fields;
  - one committed analysis output older than its script.

| Criterion | Result |
|---|---|
| R1 records | **fail**: 2 144 of 2 422 records identical; 3 of 3 whole files identical. The 278 different records are in `sr_law_predict.json.gz` (242) and `v13d_runs.jsonl.gz` (36). |
| R2 analyses | **fail**: 12 of 28 result files byte-identical, 16 different |
| R3 numbers | **holds**: 0 of 271 used macros differ (1 of 346 unused macros differs: \vuCoreh, a core-hour total) |
| R4 figures | **fail**: `v16_figures` equal; `v13_figures` equal up to the order of points; `v18_figures` differs in 15 floats by at most 4.4e-14 relative |
| R5 literal constants | **holds**: all checks pass; \vwCf recomputes to 0.4323, which rounds to 0.43 |
| R6 design input | **holds**: `v13d_T3_points.json`, 42 of 42 points identical |
| Named test (v11 K1 vs d4563be) | **holds**: K1r 666 and K1c 63 records identical, so the RNE and SR draws are unchanged by that commit |

### Environment

| | |
|---|---|
| Host | Ubuntu 24.04.4, kernel 6.8.0-111-generic, Intel Core i7-12700 (20 hardware threads, AVX2, no AVX-512), 31 GiB RAM, shared with other users (load from them 5 to 12) |
| Toolchain | gcc 13.3.0, uv 0.11.7, Python 3.12.13 |
| Libraries | numpy 2.5.4 with its bundled OpenBLAS 0.3.34 (Haswell kernel selected at run time), numba 0.68.1, llvmlite 0.50.0, matplotlib 3.11.2 |
| Commit | 4182b94 for the 14 groups (jobs 188–201); 598649b for the final step (job 203; it changes only `artifact/figdata.py`) |
| Queue | one job queue (task spooler); groups ran one at a time, at nice 19, with 6 workers (3 for v17 block N) |
| Dates | 2026-11-21 15:20 to 2026-11-23 03:27 JST |

### Cost

The plan was 191.3 core-hours (the recorded run times) and 35 to 40 h of wall time with 6 workers. The actual total was 35.9 h of wall time and 182.0 CPU-hours (user time) for the 14 groups. On top came the smoke test (1.3 h, 1.8 CPU-hours) and the final step (3 min).

| Group | Recorded h (plan) | Wall h | CPU h |
|---|---|---|---|
| v19_20 | 2.7 | 0.93 | 2.5 |
| v11_12_13mom | 3.4 | 1.72 | 10.0 |
| v18 | 5.3 | 1.07 | 4.5 |
| v16 | 9.4 | 1.65 | 9.9 |
| sr_law | 11.3 | 3.92 | 23.5 |
| v13s | 11.3 | 2.20 | 11.0 |
| v14 | 15.9 | 2.93 | 12.3 |
| v13c | 14.3 | 2.53 | 11.1 |
| v13d | 19.5 | 2.63 | 15.7 |
| v15_2 | 13.1 | 2.17 | 12.5 |
| v17 | 21.1 | 5.13 | 17.3 |
| v15_1_mech | 6.9 | 1.17 | 5.2 |
| v15_1_mass | 25.4 | 3.87 | 22.6 |
| v15_1_runs | 31.8 | 4.02 | 23.7 |
| **Total** | **191.3** | **35.9** | **182.0** |

In v11_12_13mom and sr_law, the CPU time exceeds the recorded time. Their prediction steps call LAPACK, and OpenBLAS may run one thread per hardware thread in each worker. This was not measured.

### R1: records, per group

| Group | File | Compared | Identical | Different |
|---|---|---|---|---|
| v19_20 | v19_stab.jsonl.gz | 16 | 16 | 0 |
| | v20_runs.jsonl.gz | 8 | 8 | 0 |
| v11_12_13mom | v11_runs.jsonl.gz | 729 | 729 | 0 |
| | v11_pred_K1.json | 183 | 183 | 0 |
| | v12_momentum.json, v13_momentum.json | whole | identical | |
| v18 | v18_runs.jsonl.gz | 12 | 12 | 0 |
| | v18_smoke.jsonl.gz | 9 | 9 | 0 |
| v16 | v16_runs.jsonl.gz | 124 | 124 | 0 |
| sr_law | sr_law_runs.jsonl.gz | 196 | 196 | 0 |
| | **sr_law_predict.json.gz** | 268 | 26 | **242** |
| v13s | v13s_pred.jsonl | 20 | 20 | 0 |
| | v13s_runs.jsonl.gz | 20 | 20 | 0 |
| v14 | 8 files (M, P, U, U trunc, V, V trunc, V kicks, R traj) | 93 | 93 | 0 |
| v13c | v13c_runs.jsonl.gz | 26 | 26 | 0 |
| v13d | v13d_cand.jsonl | 42 | 42 | 0 |
| | v13d_pred.jsonl | 130 | 130 | 0 |
| | **v13d_runs.jsonl.gz** | 190 | 154 | **36** |
| v15_2 | v15_2_sums.json | whole | identical | |
| | v15_2_runs.jsonl.gz | 21 | 21 | 0 |
| v17 | v17_runs.jsonl.gz | 69 | 69 | 0 |
| v15_1_mech | v15_1_mech, v15_1_multi, v15_1_stab | 56 | 56 | 0 |
| v15_1_mass | v15_1_mass.jsonl.gz | 96 | 96 | 0 |
| v15_1_runs | v15_1_runs.jsonl.gz | 114 | 114 | 0 |

Every simulation record is bitwise identical apart from `seconds`. The two failures are:

**`sr_law_predict.json.gz`: 242 of 268 records differ.**
- **First difference:** key `U=0.00125|chi0=0.01|n=117|…|set=WP2`, field `.b[1]`: −3.0030689194697434e-06 against the committed −3.0030689194697426e-06.
- **Size:** mostly 1 to 20 ulp. The largest relative difference, 198, is on quantities near zero.
- **Cause:** the file was produced on the Windows PC. Rerun there, it is identical in all 268 records.
  - Its prediction step uses numpy's eig, svd, fft and transcendental functions.
  - numpy's Windows (MSVC) and Linux (gcc) builds give results that differ at the ulp level.
  - Neither threads nor the BLAS kernel cause it: OpenBLAS selects the Haswell kernel on both hosts, and a single-threaded run on the Linux host gives the same differences.
- **Propagation:**
  - R2: `sr_law_wp2.json` has 437 numbers that differ from a regeneration on the committed records on the same host. The largest is `T7.small_chi[23].z_bias`, −0.2705 against −0.2669 (1.3 %).
  - R3: no macro changes.

**`v13d_runs.jsonl.gz`: 36 of 190 records differ.**
- **Which records:** the T4 runs (BF16, SR, r = 20.48; collision std and proj; imposed, removed or no initial velocity).
- **First difference:** key `U=0.08|chi0=0.01|coll=proj|iv=impose|n=41|…`, field `.mean_kx`: length 102 against the committed 64.
- **What differs:** only five summary fields, `mean_th`, `var_th`, `mean_kx`, `var_kx` and `rms_th_minus_kx`. Every other field is bitwise identical, including the per-replica series `th_sub` and `kx_sub`.
- **Cause:** commit e7ffd9a (2026-11-15) changed these statistics in `scripts/v13_drift.py` from averaging over time (one value per replica) to averaging over replicas (one value per time). The committed T4 records were made before that commit.
- **Evidence:** the 3 cheapest of the 36, rerun on the same host with the driver at 8ffd789 (the commit before e7ffd9a), are bitwise identical to the committed records.
- **Propagation:** none. The analysis computes these statistics from `th_sub` and `kx_sub`, and the regenerated `v13d.json` is the same with the rerun records as with the committed ones.

### R2: analyses

All 25 analyses and all 9 numbers scripts exited with 0.
- **Identical (12 of 28):** v12_momentum, v13_momentum, v14R, v15_1_mass_cmp, v15_1_mass_mech, v15_1_post, v15_2, v15_2_recheck, v17, v18, v19, v20_spectra.
- **Different (16):** listed below.

To separate the causes, the analyses were also run on the committed records, with nothing substituted:
- on the run host, as job 204;
- on the Windows PC that produced most committed outputs.

Each different file falls into one or more of the classes in this table:

| Cause | Files | Size of the differences |
|---|---|---|
| **Run time.** `seconds` of the records flows into `core_h` and `seconds` of the analyses | v14M, v14P, v14U, v14V, v15_1, v15_1_mass, v16 | only those fields; otherwise the files equal the regeneration from the committed records on the same host |
| **Analysis host.** The committed file was produced on the Windows PC; there it regenerates bitwise, on the Linux host it does not | sr_law_wp2, v15_1_mass, v15_1_review_check, v16, v16_stage1, v20, v20_inventory | at most 3e-13 relative, except quantities near zero (v20 `S[1].top[1].rate` 2.4e-15 against 1.8e-16; v15_1_review_check `trunc[15].theta` 1.3e-11 against −7.4e-12) |
| **Row order.** Same content, rows in another order. The committed order is reproduced on neither host | v13c.json (rows `A[44]` and `A[45]`, U 0.01 and 0.08, swapped; they tie on the sort key), v13d_T4.md (46 of 48 lines in another order, the same lines) | none |
| **Older than its script.** Reproduced on neither host | v11_K1.json: the regenerated file has a field `U` in each of its 183 `sr` rows. `scripts/v11_controls.py` changed (5ee540a, 2026-11-14 22:49) after the file was committed (cdfb1fc, 05:58 the same day). | one added field; 17 numbers differ by at most 2.6e-14 on the Linux host, none on Windows |
| **Last digit, both hosts** | v13d.json: 4 numbers | at most 2.2e-16 relative |
| **sr_law_predict** (R1 above) | sr_law_wp2 | 437 numbers, at most 1.3 % (a z statistic) |

### R3: numbers

The 9 numbers scripts write 617 macros.
- **Used in the paper (271):** all equal their committed strings. The rerun was compared when the paper used 272; the 272nd, \vvAbsM, left the abstract at 1147984 and was among the identical ones. CRITERIA.md, written before, still says 272.
- **Unused:** one differs, \vuCoreh (9.4 committed, 9.9 regenerated). It is the core-hour total of v16, so it follows the run time.

### R4: figures

The figure data of the regenerated results were compared with those of a pristine copy of the commit, both dumped on the run host.

| Figure script | Figure | Result |
|---|---|---|
| v16_figures | fig_v16_rtn, fig_v16_size, fig_v16_step (Fig. 4) | equal |
| v13_figures | fig_v13_walk (Fig. 2), fig_v13_nx, fig_v13_wb | equal |
| | fig_v13_iv | **differs**: 194 entries, equal up to the order of the points. The rows come from `v13d_T4.md` (R2, row order), so the points are drawn in another order |
| v18_figures | fig_v18_line, fig_v18_step (Figs. 1, 3) | equal |
| | fig_v18_square (Fig. 5) | **differs**: 15 floats, at most 4.4e-14 relative, in error bars. They come from the inputs regenerated on the Linux host (R2, analysis host). On the committed inputs, the Windows and Linux dumps of this figure are identical. |

The first attempt of the final step (job 202) stopped in this step. `figdata.py` rendered the figures, they use LaTeX text, and the run host has no LaTeX. Since 598649b, `figdata.py` reads the plotted data from the figure objects without rendering. On the Windows PC, its dumps are byte-identical with and without rendering, for all three scripts.

### R5 and R6

All literal checks of R5 pass:
- \vyNa = 38 and \vyNb = 24: the lattices of v15_1_mass block B are [24, 38].
- \vyUo = 0.08 and \vyFlowHi = 0.08.
- \vuReps = 64 and \vuWn = 96.
- \vxUcoll = 0.01.
- \vxomtop = 1.98.
- \vxtSom, \vxtPom and \vxtPomhi: 1.2 to 1.9, 1.2, and 1.5 and 1.9.
- \vpOm*x and \vpChiRule = 0.03.
- \vqUkd = 2.09, from the record's 2.0944.
- \vwCf: 0.4323 recomputed, which prints as 0.43.

R6: `t3_points.py` rebuilds the 42 points of `v13d_T3_points.json` identically.

### What this means for the paper

- Every number the paper prints is reproduced by the rerun, and so is every plotted point, up to point order and 4.4e-14 relative.
- The failures under the written criteria are byte-level ones:
  - the libraries' platform builds;
  - two stale or reordered committed analysis outputs;
  - one record layout that changed after the runs;
  - run-time fields.
- The commit's records were produced on two hosts: the simulations on the Linux host, most analyses and `sr_law_predict` on the Windows PC (see the README). An exact rerun of every file therefore needs both hosts.
