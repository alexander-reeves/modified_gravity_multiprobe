#!/bin/bash
# Reference run of Rezaie's SYSNet (PyTorch, https://github.com/mehdirezaie/sysnetdev) on the table that
# 02_nn_selection_function.ipynb writes, with the same settings as the notebook's JAX network. The notebook
# compares the two selection functions.   sbatch sysnetdev_reference.sbatch
#SBATCH -A es_refre
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH -t 08:00:00
#SBATCH -J sysnetdev-ref
#SBATCH -o /cluster/work/refregier/alexree/multiprobe_desi_act_isw/notebooks/investigate_desils_systematics/data/products/sysnetdev_reference_%j.log
set -euo pipefail
PRODUCTS=/cluster/work/refregier/alexree/multiprobe_desi_act_isw/notebooks/investigate_desils_systematics/data/products
SYSNET=/cluster/work/refregier/alexree/external/sysnetdev
PY=/cluster/project/refregier/areeves/cosmo-autoresearch-venv/bin/python   # an environment with PyTorch
SITE=/cluster/scratch/areeves/sysnetdev_site                               # the two packages it lacks
[ -d $SYSNET ] || git clone https://github.com/mehdirezaie/sysnetdev.git $SYSNET
export https_proxy=http://proxy.ethz.ch:3128 http_proxy=http://proxy.ethz.ch:3128   # compute nodes reach PyPI through the proxy
if [ ! -d $SITE/fitsio ]; then
    mkdir -p $SITE/mpi4py
    uv pip install --quiet --python $PY --target $SITE fitsio
    echo "MPI = None   # sysnet.lab imports mpi4py; the serial pipeline never uses it" > $SITE/mpi4py/__init__.py
fi
export PYTHONPATH=$SITE:$SYSNET OMP_NUM_THREADS=4
LR_MAX=${LR_MAX:-0.01}; LR_MIN=${LR_MIN:-0.0001}
rm -rf $PRODUCTS/sysnetdev_output
$PY -m sysnet -i $PRODUCTS/sysnetdev_input.fits -o $PRODUCTS/sysnetdev_output -ax all --model dnnp --loss pnll \
    --optim adamw --scheduler cosann --nn_structure 4 20 -bs 512 -ne 70 -nc 20 -k -lr $LR_MAX --eta_min $LR_MIN
rm -rf $PRODUCTS/sysnetdev_output/model_*      # 100 checkpoints; the predictions are in nn-weights.fits
