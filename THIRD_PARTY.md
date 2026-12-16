# Third-party material

## FP16C conversion of Lehmann et al. (`scripts/v24_runs.py`)

The functions `enc_c` and `dec_c` of `scripts/v24_runs.py` (the FP32 to FP16C conversion and its inverse) and the
reference transcription used by its check 5 are transcribed from Listing 1 (`float_to_half_custom`,
`half_to_float_custom`; Appendix 8.8) of

> M. Lehmann, M. J. Krause, G. Amati, M. Sega, J. Harting, and S. Gekle, "On the accuracy and performance of the
> lattice Boltzmann method with 64-bit, 32-bit and novel 16-bit number formats" (title of the arXiv version), Phys. Rev. E **106**, 015308
> (2022), <https://doi.org/10.1103/PhysRevE.106.015308>; arXiv:2112.08926v2,
> <https://arxiv.org/abs/2112.08926>.

The transcription was made from the typeset listing of the arXiv version (v2), which arXiv distributes under the
Creative Commons Attribution 4.0 International License (CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>;
license shown on the arXiv abstract page, checked 2026-12-16). No code was taken from any software package.

Changes: the C listing was rewritten in Python (numba) operating on the bits of a float32 held as uint32; the check
re-expresses lines 33–44 of the listing line by line in Python integers. The rounding behaviour (ties away from
zero, saturation) follows the listing's code, not its comment.

## Dependencies

The environment (`pyproject.toml`, `uv.lock`) installs numpy (BSD-3-Clause), numba and llvmlite (BSD-2-Clause),
ml_dtypes (Apache-2.0) and pytest (MIT); the number and figure scripts also use scipy (BSD-3-Clause) and matplotlib
(Matplotlib license). None is included in this repository.
