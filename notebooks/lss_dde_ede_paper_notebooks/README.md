# Data vs Best-fit Overplot

This folder contains a notebook that loads the measured combined-probes data vector,
the simulation-based covariance matrix, and the neural-network emulator theory
predictions, then overlays them for visual comparison.

## Contents

| File | Description |
|------|-------------|
| `overplot_data_bestfit.ipynb` | Load data, covariance, emulators, and MCMC chains; plot data vs best-fit for all spectra |

## What the notebook does

**Inputs:**
1. **Data vector** — UFalcon pseudo-Cℓ spectra (`ufalcon_spectrafiducial_2048.hdf5`), the
   fiducial measured signal at nside=2048
2. **Covariance matrix** — Simulation-based covariance from 3000 UFalcon realisations
   (`ufalcon_spectra_noise=True_masking=True_num_reals=3000_apo1.0_nside2048.hdf5`)
3. **Emulators** — Seven JAX neural-network emulators loaded via UPanda's `IntegratedModel`
   (TT, TE, EE, kk, WL, LSS-no-WL, BAO); separate sets for ΛCDM and w0wa parameter spaces
4. **MCMC chains** — ΛCDM chains (LSS-alone) and w0wa chains (hillipop+lollipop+BAO)

**Outputs:**
- `shear_spectra_vs_bestfit.pdf` — 5×5 tomographic shear power spectrum matrix
- `auto_correlations.pdf` — Auto-correlation spectra (ll, cc, kk, lk, ck)
- `cross_spectra.pdf` — Cross-correlation spectra (kg, lg, cg, tg, lt, ct, kt)

**Spectra included:**
- Weak lensing shear: 15 tomographic EE pairs
- Auto-correlations: galaxy clustering (LOWZ, CMASS), CMB lensing kk, and crosses
- Cross-correlations: galaxy × lensing, temperature × galaxy, temperature × lensing

## Data file paths

All data files required by this notebook are listed in
[DATA_PRODUCTS.md](../../DATA_PRODUCTS.md). The notebook currently uses absolute paths
pointing to the cluster installation of `multiprobe_framework`. To run on a different
system, set the `DATA_ROOT` environment variable (see `DATA_PRODUCTS.md`).

## Environment

```bash
# Set LD_LIBRARY_PATH for CUDA/JAX
VENV=/cluster/project/refregier/areeves/cosmo-autoresearch-venv
NV=$VENV/lib/python3.11/site-packages/nvidia
NVIDIA_PATHS=$(find $NV -name "lib" -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NVIDIA_PATHS}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"

$VENV/bin/jupyter lab
```

Required packages: `UPanda`, `multiprobe_framework`, `jax`, `h5py`, `matplotlib`, `emcee`.
All declared in [pyproject.toml](../../pyproject.toml).

## UPanda emulator loading pattern

```python
from UPanda.config import set_jax_enabled
set_jax_enabled(True)  # must be called before any emulator is loaded
from UPanda import integrated_model_jax as IntegratedModel_mod

M = IntegratedModel_mod.IntegratedModel(None, None, None, None)
M.restore('/path/to/emulator_dir')  # loads model.h5 + .pkl
prediction = M.predict({'param_name': jnp.array([value]), ...})[0]
```
