# paper/: number files, figure data and their generators

The manuscript itself is not in this repository. Every number in its text is a macro defined in one of the number
files here, generated from the run records in `../results/`; no number file is edited by hand. The manuscript reads
them in this order, and a later file may redefine a macro of an earlier one:

1. `v13_numbers.tex` ... `v20_numbers.tex`, each written by the script of the same name in `scripts/`, with a copy
   of its values in `data/`.
2. `v21_numbers.tex`, written by `scripts/v21_numbers.py` from `../results/v21b_runs.jsonl.gz`.
3. `v22_numbers.tex`, written by `scripts/v22_numbers.py`: it reruns the blocks of `v21_numbers.py` with the cells at
   omega = 1.95 without a uniform flow pooled with the v22 and v22b records (`../notes/v22pool-prereg.md`), and writes
   every macro with its value to `data/v22_numbers.json`.
4. `v24_numbers.tex`, written by `scripts/v24_numbers.py` from `../results/v24_runs.jsonl.gz` through
   `../scripts/v24_posthoc.py`: the relative L2 error of the velocity, the viscosity error and the phase error
   (`../notes/v24-design.md` §§11–12), and the comparison with the baseline. Values in `data/v24_numbers.json`.

`scripts/v21_figures.py` draws Figs. 1 and 2 (`fig_v21_step.pdf`, `fig_v21_walk.pdf`) with the plotted values in
`data/v21_figures.json`; `scripts/v24_figures.py` draws Figs. 3 and 4 (`fig_v24_line.pdf`, `fig_v24_square.pdf`) with
`data/v24_figures.json`. The commands are in `../README.md`.

The other scripts, `tab_*.tex` and the older files of `data/` belong to earlier drafts and are kept as records.

Naming: the manuscript calls the comparison scheme with 32-bit arithmetic and 16-bit storage the *mixed-precision
scheme*; the scripts, records and registrations call the same arm the *control* (`arith` = "fp32"). The *baseline*
of the manuscript, BGK in FP32 with the FP16C store of Lehmann et al., is the v24 arm with `store` = "fp16c".
