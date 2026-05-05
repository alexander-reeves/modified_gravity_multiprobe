# DES Y3 3x2pt Data Investigation

This folder contains a notebook for exploring the DES Year 3 (Y3) cosmic shear data
provided by Carlos Garcia Garcia.

## Contents

| File | Description |
|------|-------------|
| `desy3_gng_sacc_pymaster.ipynb` | Load and inspect the DES Y3 shear SACC bundle; plot tomographic EE power spectra |

## Data

The notebook loads a single SACC FITS file:

```
cls_DESY3_cov_GNG.fits
```

This file is **not** committed to the repository. See [DATA_PRODUCTS.md](../../DATA_PRODUCTS.md)
for where to obtain it.

**Contents of the SACC file:**
- 4 tomographic weak-lensing source bins (`DESY3wl__0` through `DESY3wl__3`)
- 4 power spectrum types: `cl_ee`, `cl_eb`, `cl_be`, `cl_bb`
- 1404 total data points across 39 NaMaster bandpower bins (linear binning, ℓ ∈ [2, 12287])
- A 1404×1404 Gaussian covariance matrix computed with NaMaster

## What the notebook does

1. Loads the SACC bundle via the `sacc` library
2. Inspects data types, tracers, and covariance structure
3. Reconstructs NaMaster bandpower windows using linear ℓ binning
4. Plots all 10 upper-triangle tomographic EE shear power spectra
   (C_ℓ^EE with error bars from the diagonal covariance)

## Environment

Activate the project venv and source the environment setup before running:

```bash
source /cluster/work/refregier/alexree/multiprobe_desi_act_isw/setup_environment.sh
VENV=/cluster/project/refregier/areeves/cosmo-autoresearch-venv
$VENV/bin/jupyter lab
```

Required packages: `sacc`, `pymaster` (`nmt`), `numpy`, `matplotlib`.
Both are declared in [pyproject.toml](../../pyproject.toml).
