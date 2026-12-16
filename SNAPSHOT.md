# Snapshot

Exported without history by `tools/make_public_snapshot.py` of the development repository (kept private).

- Version: `v24.1.79` (the manuscript version, `\draftversion` of `paper/main.tex` at the source commit)
- Source commit: `fd1081eb4e0f903db76ab0951594ba041dd9b566`
- Records added from commits outside the source branch, each the head of a closed pull request whose records were
  not merged:
  - v23 (`notes/v23-design.md`, `results/v23*`, `scripts/v23_*.py`): `{commit_v23}`
  - D1Q3 probe (`notes/d1q3-probe*.md`, `results/d1q3*`, `scripts/d1q3_probe.py`, `tests/test_d1q3_exact.py`):
    `{commit_d1q3}`
  - reference check of the v21 text (`notes/refcheck-v21.md`): `a868b5d0922fc94c87b54740defd2ab281e7590d`

Left out: the manuscript sources and builds, the mock referee reports and the responses to them, outlines and claim
lists of earlier drafts, and notes on the writing process.

Changed in the export (no number, verdict, date or criterion): raw-data locations outside the repository are written
`<data-root>/...` (the raw per-step output was never committed); the compute hosts are named host A, B and C; the
supervisor role in some notes is written "the author"; quoted remarks in Japanese are translated into English and
marked as translations; one diagnostic script imports from its own folder instead of an absolute path;
`paper/scripts/v22_numbers.py` skips its manuscript-citation guard when the manuscript is absent.

Check of this snapshot (2026-12-16, Windows laptop, outside the development repository): `uv sync`, then the
commands of `README.md`, in 8 minutes, with Python 3.12.13, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2. Every
`paper/*_numbers.tex` and every `paper/data/*.json` came out identical to the committed files apart from line endings,
except one value in `paper/data/v13_numbers.json` (`Tcorr`, 16th significant digit), which no macro prints.
