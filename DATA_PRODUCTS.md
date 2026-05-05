# Data Products

This document lists all data files required to run the notebooks and MCMC pipeline
in this repository. Files are grouped by analysis notebook / use case.

All files listed in Sections 1–2 are stored on the Euler cluster filesystem and are
readable by any Euler user.

---

## Section 1 — DES Y3 cosmic shear data

Used by: `notebooks/investigate_DES_data/desy3_gng_sacc_pymaster.ipynb`

| File | Format | Size | Description |
|------|--------|------|-------------|
| `cls_DESY3_cov_GNG.fits` | FITS / SACC | 150 MB | DES Y3 cosmic shear data bundle |

**Details:**
- Source: provided by Carlos Garcia Garcia (IFT Madrid)
- 4 tomographic weak-lensing bins (`DESY3wl__0` through `DESY3wl__3`)
- Power spectrum types: `cl_ee`, `cl_eb`, `cl_be`, `cl_bb` — 1404 data points total
- 39 NaMaster bandpower bins, linear ℓ binning, ℓ ∈ [2, 12287]
- Covariance: 1404×1404 Gaussian matrix computed with NaMaster

**Euler path (readable by all Euler users):**
```
/cluster/work/refregier/alexree/multiprobe_framework/cls_DESY3_cov_GNG.fits
```

---

## Section 2 — Combined-probes pipeline data

Used by: `notebooks/lss_dde_ede_paper_notebooks/overplot_data_bestfit.ipynb`
and by the MCMC pipeline (`scripts/run_mcmc.py`).

All files below are readable by any Euler user.

### Data vector

| File | Format | Size | Description |
|------|--------|------|-------------|
| `ufalcon_spectrafiducial_2048.hdf5` | HDF5 | 175 MB | Measured pseudo-Cℓ data vector at nside=2048 |

**Euler path:**
```
/cluster/work/refregier/alexree/multiprobe_framework/src/multiprobe_framework/combined_probes_data/data_cls/ufalcon_spectrafiducial_2048.hdf5
```

### Simulation-based covariance matrix

| File | Format | Size | Description |
|------|--------|------|-------------|
| `ufalcon_spectra_noise=True_masking=True_num_reals=3000_apo1.0_nside2048.hdf5` | HDF5 | 203 MB | Covariance from 3000 UFalcon N-body realisations |

**Euler path:**
```
/cluster/work/refregier/alexree/multiprobe_framework/src/multiprobe_framework/combined_probes_data/UFalcon_cls/final_for_data_analysis/ufalcon_spectra_noise=True_masking=True_num_reals=3000_apo1.0_nside2048.hdf5
```

### Emulator model files

Seven neural-network emulators, each stored as a `model.h5` (Keras weights) and
`.pkl` (scaler + config) pair. Two sets: one for ΛCDM, one for w0wa.

| Directory | Parameter space | Emulators included |
|-----------|----------------|-------------------|
| `saved_models/fiducial_2048/` | ΛCDM | tt, te, ee, kk, wl, lss_no_wl, bao |
| `saved_models/w0wa_2048/` | w0waCDM | tt, te, ee, kk, wl, lss_no_wl, bao |

**Euler path:**
```
/cluster/work/refregier/alexree/multiprobe_framework/src/multiprobe_framework/combined_probes_data/saved_models/fiducial_2048/
/cluster/work/refregier/alexree/multiprobe_framework/src/multiprobe_framework/combined_probes_data/saved_models/w0wa_2048/
```

**Loading pattern (via UPanda):**
```python
from UPanda.config import set_jax_enabled
set_jax_enabled(True)  # required before loading any emulator
from UPanda import integrated_model_jax as IntegratedModel_mod

M = IntegratedModel_mod.IntegratedModel(None, None, None, None)
M.restore('/cluster/work/refregier/alexree/multiprobe_framework/src/multiprobe_framework/combined_probes_data/saved_models/fiducial_2048/tt_emu')
```

### Pipeline configuration

| File | Format | Description |
|------|--------|-------------|
| `config_fiducial.yaml` | YAML | Spectra indices, ℓ-range, tomography, masking setup |

**Euler path:**
```
/cluster/work/refregier/alexree/multiprobe_framework/src/multiprobe_framework/configs/pipeline_configs/config_fiducial.yaml
```

### MCMC chains

| File | Format | Size | Description |
|------|--------|------|-------------|
| `chains/lcdm/chains_lss_alone.npy` | NumPy | 54 MB | ΛCDM chain samples (LSS-alone) |
| `chains/lcdm/loglikes_lss_alone.npy` | NumPy | 8 MB | ΛCDM log-likelihoods |
| `chains/w0wa/chains_hillipop_lollipop_plus_bao.npy` | NumPy | 212 MB | w0wa chain (hillipop+lollipop+BAO) |
| `chains/w0wa/loglikes_hillipop_lollipop_plus_bao.npy` | NumPy | 17 MB | w0wa log-likelihoods |

**Euler path:**
```
/cluster/work/refregier/alexree/multiprobe_framework/chains/lcdm/
/cluster/work/refregier/alexree/multiprobe_framework/chains/w0wa/
```

---

## Section 3 — CMB lensing likelihood data (bundled with UPanda)

These files ship inside the UPanda package and are installed automatically.
No separate download needed.

**Location after install:**
```
<site-packages>/UPanda/likelihoods/data/planck_2018_lensing/
```

| File | Description |
|------|-------------|
| `cl_hat.txt` | Planck 2018 reconstructed lensing Cℓ |
| `covariance.txt` | Lensing Cℓ covariance matrix |
| `theory_offset.txt` | Lensing theory offset vector (PP corrections) |
| `binning_plus_correction_matrix.txt` | Bandpower binning and correction matrix |

---

## Section 4 — EDE converter emulator

Pre-trained parameter-space transformer (sigma8/h → theta_s/A_s) for EDE models.
Bundled directly in this repository — no separate download needed.

**Location:**
```
notebooks/lss_dde_ede_paper_notebooks/data/converter_ede/
```

| File | Format | Description |
|------|--------|-------------|
| `converter_ede_model.h5` | HDF5 / Keras | EDE converter network weights |
| `converter_ede.pkl` | Pickle | EDE converter scaler and configuration |
