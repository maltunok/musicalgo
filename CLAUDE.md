# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`music_doa` is a small NumPy/SciPy library for MUSIC direction-of-arrival estimation on a uniform linear array (ULA), together with a tutorial notebook that explains it step by step and produces the figures shown in the README.

## Commands

The virtual environment lives in `.venv/` (Windows: `.venv\Scripts\Activate.ps1`).

```bash
pip install -r requirements.txt            # numpy, scipy, matplotlib, jupyterlab, pytest
pytest -q                                  # full test suite (pyproject sets testpaths and pythonpath=".")
pytest tests/test_music.py::test_root_music_matches_truth -q   # a single test
pytest -q -k source_count                  # tests matching a name
jupyter lab notebooks/MUSIC_DOA_tutorial.ipynb
```

There is no linter or formatter configured.

## Architecture

- `music_doa/core.py` holds all of the algorithm code as pure functions, with no classes or state. The functions follow the processing chain: `simulate_snapshots` → `sample_covariance` → `estimate_num_sources` (MDL/AIC) → `noise_subspace` → `music_spectrum` / `root_music` → `find_doas`. `esprit` (LS/TLS) branches off after the eigendecomposition: it uses the signal subspace rather than the noise subspace and returns angles directly. Alongside the chain sit `bartlett_spectrum` (baseline beamformer), `spatial_smoothing` (for coherent sources; it returns an L×L matrix, so downstream calls see a smaller array), and `crb_stochastic` / `match_rmse` (for Monte-Carlo evaluation).
- `music_doa/__init__.py` re-exports `core.__all__`. A new public function must be added to `__all__` in `core.py` before `import music_doa as md` can see it.
- `music_doa/plotting.py` holds the shared figure style. `apply_style()` sets the rcParams, and the `COLORS` dict gives each method a fixed color (music, bartlett, root, esprit, crb, truth, smooth). Reuse those colors in new figures.
- `notebooks/MUSIC_DOA_tutorial.ipynb` imports the package by adding the repo root to `sys.path`, so it expects to run with `notebooks/` as the working directory. It writes `figures/01_…png` through `figures/08_…png`, which the README embeds. If you change the algorithm or the plots, re-run the notebook so the figures and the README's RMSE table stay consistent.

## Conventions

- Angles in the public API are in **degrees**, measured from broadside, with positive angles towards element M-1. The one exception is `steering_derivative`, which differentiates with respect to radians.
- Element spacing `d` is in **wavelengths** (default 0.5), so carrier frequency never appears in the code.
- Steering vectors use the sign `exp(-j·2π·d·m·sinθ)`. `root_music` and `esprit` rely on this sign when they map roots or eigenvalues back to angles.
- Array shapes are: `X` (M, N) snapshots, `A` (M, K) steering matrix, `S` (K, N) source signals.
- Noise power is fixed at 1, so `snr_db` sets each source's power.
- Covariance is `X Xᴴ / N`. Do not use `np.cov`, which removes the mean and divides by N-1.
- Eigendecompositions use `np.linalg.eigh`, with eigenvalues sorted in descending order (`_eigh_descending`).
- In the notebook, section 8.1 re-seeds `default_rng(7)` so that ESPRIT runs on exactly the same snapshots as the section 7 Monte-Carlo, and it reuses section 7's `rmse` and `crb` arrays. Keep the two loops in step if either one changes.
- If a spectrum has fewer than K peaks, `find_doas` returns fewer than K angles. This is intentional and not an error. `match_rmse` charges a penalty for each missing estimate.
- Tests are stochastic but seeded (`rng=<int>`), so pass a seed in any new test.
