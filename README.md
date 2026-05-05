# multiprobe_desi_act_isw

Minimal pipeline for DESI Legacy Survey × ACT DR6 lensing × Planck ISW combined-probes analysis.

This repo is a focused subset of the
[multiprobe_framework](https://cosmo-gitlab.phys.ethz.ch/alexander.reeves/multiprobe_framework),
containing only the scripts, configs, and notebooks needed for the ACT+DESI+ISW analysis.

## Repository structure

```
multiprobe_desi_act_isw/
├── src/multiprobe_desi_act_isw/   # Main Python package
│   ├── covariance.py              # NaMaster covariance estimation
│   ├── emulator.py                # Emulator loading and inference setup
│   ├── process_data.py            # Data vector preparation
│   ├── theory_code.py             # CLASS-based theory code
│   ├── theory_utils.py            # Theory utilities
│   └── utils.py                   # General utilities
├── scripts/                       # Standalone analysis scripts
│   ├── run_mcmc.py                # Main MCMC inference driver
│   ├── train_emulator.py          # Emulator training
│   ├── compute_*.py               # Covariance / observable computation
│   ├── create_namaster_*.py       # NaMaster workspace / covariance creation
│   └── setup_environment.sh       # Cluster environment setup
├── configs/
│   ├── emulator_configs/          # Emulator architecture and index configs
│   ├── mcmc_configs/              # Per-experiment MCMC YAML configs
│   └── pipeline_configs/          # Fiducial pipeline config
├── notebooks/
│   ├── investigate_DES_data/      # DES Y3 3x2pt data exploration
│   └── lss_dde_ede_paper_notebooks/  # Data vs best-fit overplot
└── tests/
```

## Installation

The package uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Install the package and all dependencies (including UPanda)
uv pip install -e ".[dev]" --python $VENV/bin/python
```

UPanda is declared as a git dependency and will be fetched automatically from
cosmo-gitlab. To install it manually:

```bash
UV_CACHE_DIR=/cluster/project/refregier/areeves/uv-cache \
  uv pip install git+ssh://git@cosmo-gitlab.phys.ethz.ch/alexander.reeves/upanda.git \
  --python $VENV/bin/python
```

> **Note on multiprobe_framework:** this repo uses `multiprobe_framework` as a
> **data dependency only** — the emulator weights, covariance matrices, chains, and
> pipeline configs all live inside that installation on Euler. See
> [DATA_PRODUCTS.md](DATA_PRODUCTS.md) for the full paths. No code from
> `multiprobe_framework` needs to be run directly.

## Environment setup (Euler cluster)

Source the environment script before running any scripts or notebooks:

```bash
source setup_environment.sh
```

For GPU-accelerated JAX (emulator inference), also set `LD_LIBRARY_PATH`:

```bash
VENV=/cluster/project/refregier/areeves/cosmo-autoresearch-venv
NV=$VENV/lib/python3.11/site-packages/nvidia
NVIDIA_PATHS=$(find $NV -name "lib" -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NVIDIA_PATHS}/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"
```

Python venv: `/cluster/project/refregier/areeves/cosmo-autoresearch-venv`

## Data products

All data files required to run the notebooks and MCMC pipeline are described in
[DATA_PRODUCTS.md](DATA_PRODUCTS.md).

## Running an MCMC analysis

```bash
VENV=/cluster/project/refregier/areeves/cosmo-autoresearch-venv
$VENV/bin/python scripts/run_mcmc.py \
    --config configs/mcmc_configs/act_desi_configs/lcdm/<config>.yaml
```

## External dependencies

| Package | Source | Purpose |
|---------|--------|---------|
| [UPanda](https://cosmo-gitlab.phys.ethz.ch/alexander.reeves/upanda) | cosmo-gitlab | Emulator loading, CMB/BAO likelihoods, MCMC runner |
| [multiprobe_framework](https://cosmo-gitlab.phys.ethz.ch/alexander.reeves/multiprobe_framework) | cosmo-gitlab (Euler) | **Data only** — emulator weights, covariance, chains, configs |
| [UFalcon](https://cosmo-gitlab.phys.ethz.ch/cosmo/UFalcon) | cosmo-gitlab | N-body map / pseudo-Cℓ generation |
| pymaster | PyPI | NaMaster pseudo-Cℓ estimation |
| classy / AxiCLASS | PyPI / GitHub | Boltzmann solver |
| pyccl | PyPI | CCL for lensing kernels |
