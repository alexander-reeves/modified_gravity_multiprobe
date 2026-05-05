"""
In this script we generate training data for the emulator. We sample from a hypercube using a Latin Hypercube design and a given prior distribution.
The backend is the theory module from the pipleine which uses CLASS + CCL. If you would like to use a different code back end you will need to modify the code accordingly.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from collections import defaultdict

import h5py
import numpy as np
from tqdm.auto import tqdm

mp.set_start_method("fork", force=True)  # ← one-liner, run exactly once


def set_omp_threads(fallback: int = 4) -> None:
    """
    Set OMP_NUM_THREADS from Slurm, or fall back to the given default.
    Call this *before* importing code that spawns OpenMP threads (e.g. CLASS).
    """
    # Preferred: threads explicitly requested per task
    threads = os.getenv("SLURM_CPUS_PER_TASK")

    # Fallbacks if cpus-per-task wasn't set and we're in a multi-thread job step
    if threads is None:
        threads = (
            os.getenv("SLURM_CPUS_ON_NODE")  # total cores on this node
            or os.getenv("SLURM_JOB_CPUS_PER_NODE")  # comma-sep list per node
            or os.getenv("SLURM_NPROCS")  # total tasks in this step
        )

    # Last resort outside Slurm: use at most `fallback` logical cores
    if threads is None:
        threads = str(min(fallback, mp.cpu_count()))

    os.environ["OMP_NUM_THREADS"] = str(int(threads))  # ensure it's an int string
    # os.environ["OMP_NUM_THREADS"] = "1"


# --- use it --------------------------------------------------------------
set_omp_threads()  # default fallback = 4; change if you like
print("OMP_NUM_THREADS =", os.environ["OMP_NUM_THREADS"])
from cosmic_toolbox import logger  # noqa: E402
from scipy.stats import qmc  # noqa: E402

from multiprobe_framework import emulator, theory_code, utils  # noqa: E402

LOGGER = logger.get_logger(__name__)


def setup(args):
    parser = argparse.ArgumentParser()

    parser.add_argument("--num_samps_per_index", type=int, required=True)
    parser.add_argument(
        "--n_gridpoints",
        type=int,
        required=True,
        help="number of gridpoints in the LHC, should be equal to num_jobs*num_samples_per_index",
    )
    parser.add_argument(
        "--filename_config",
        type=str,
        required=True,
        help="pipeline config with the binning set-up and other convienent analysis parameters",
    )
    parser.add_argument(
        "--filename_config_emu",
        type=str,
        required=True,
        help="config with the priors for the different trainable parameters",
    )
    parser.add_argument(
        "--verbosity",
        default="warning",
        type=str,
        action="store",
        help="Verbosity level",
    )
    parser.add_argument(
        "--scratch",
        type=str,
        required=True,
        help="The scratch directory to store the training data",
    )
    parser.add_argument(
        "--path2wsp",
        type=str,
        required=False,
        default=None,
        help="The path to the Namaster workspace if you want to bin the LSS Cls",
    )
    parser.add_argument(
        "--spectra_subset",
        type=str,
        default="ufalcon_spectra",
        help="The subset of spectra to be used for the analysis",
    )

    parser.add_argument(
        "--ellmax",
        type=int,
        default=5500,
        help="The maximum ell value to compute the CMB Cls",
    )

    parser.add_argument(
        "--high_prec",
        action="store_true",
        help="whether to turn on high-precision settings for the theory code",
    )

    parser.add_argument(
        "--return_sigma8",
        action="store_true",
        help="whether to return sigma8 in the theory code",
    )

    parser.add_argument(
        "--l_limber",
        type=int,
        default=60,
        help="Limber crossover ell: beyond-Limber is used for ell < l_limber. "
             "Set to 0 to disable beyond-Limber integration (Limber-only). "
             "Default is 60.",
    )

    parser.add_argument(
        "--massless_neutrinos",
        action="store_true",
        help="whether to use massless neutrinos in the theory code",
    )

    args = parser.parse_args(args)

    num_samps_per_index = args.num_samps_per_index
    filename_config_emu = args.filename_config_emu
    scratch = args.scratch
    path2wsp = args.path2wsp
    n_gridpoints = args.n_gridpoints
    ellmax = args.ellmax

    config_emu = utils.load_config(filename_config_emu)
    config = utils.load_config(args.filename_config)

    setup_dict = config["analysis_setup"]
    spectra = [sp for sp in setup_dict[args.spectra_subset]]

    # set up logger and print args
    logger.set_logger_level(LOGGER, str(args.verbosity))

    LOGGER.debug(
        "######################## Read in command "
        "line arguments as ############################"
    )
    LOGGER.debug(args)
    LOGGER.debug("####################################################")

    # if scratch directory does not exist create it
    os.makedirs(scratch, exist_ok=True)

    parameters = config_emu["parameters"]

    distributions = [parameters[i]["distribution"] for i in range(len(parameters))]
    
    # Build prior_ranges based on distribution type
    # For flat distributions: (min, max)
    # For gaussian distributions: (mu, sigma) from distribution_kwargs
    prior_ranges = []
    for param in parameters:
        dist = param["distribution"]
        if dist == "flat":
            prior_ranges.append((param["min"], param["max"]))
        elif dist == "gaussian":
            # Gaussian distribution uses mu and cov (variance) from distribution_kwargs
            dist_kwargs = param.get("distribution_kwargs", {})
            mu = dist_kwargs.get("mu")
            cov = dist_kwargs.get("cov")
            if mu is None or cov is None:
                raise ValueError(
                    f"Gaussian distribution for {param['name']} requires 'mu' and 'cov' in distribution_kwargs"
                )
            sigma = np.sqrt(cov)  # Convert variance to standard deviation
            prior_ranges.append((mu, sigma))
        else:
            raise ValueError(f"Unknown distribution type: {dist}")
    return (
        spectra,
        num_samps_per_index,
        n_gridpoints,
        parameters,
        prior_ranges,
        distributions,
        scratch,
        path2wsp,
        ellmax,
        args.l_limber,
        args,
    )


def main(indices, args):
    (
        spectra,
        num_samps_per_index,
        n_gridpoints,
        parameters,
        prior_ranges,
        distributions,
        scratch,
        path2wsp,
        ellmax,
        l_limber,
        args,
    ) = setup(args)

    # create the lhc
    # set the random seed
    np.random.seed(42)
    dimension = len(parameters)
    lhd = qmc.LatinHypercube(d=dimension).random(n=n_gridpoints)

    sampled_values = emulator.sample_from_hypercube(
        lhd, prior_ranges, distributions=distributions
    )

    # create the output directory
    os.makedirs(scratch, exist_ok=True)

    for index in indices:
        start_index = index * num_samps_per_index

        end_index = start_index + num_samps_per_index
        sub_samples = sampled_values[start_index:end_index]

        cls_array = []
        params_array = []
        bad_indices = []
        skipped_indices = []
        # Add progress bar with detailed tracking
        pbar = tqdm(range(sub_samples.shape[0]), desc=f"Index {index}", unit="sample")
        for sub_sample_ind in pbar:
            params = sub_samples[sub_sample_ind]

            params_dict = {
                parameter["classy_name"]: params[i]
                for i, parameter in enumerate(parameters)
            }
            
            # Set default galaxy biases to 1.0 if not specified in the emulator config.
            # This allows bias rescaling to be applied at prediction time instead of
            # during training, reducing the parameter space dimensionality.
            for bias_key in ["bias_d1", "bias_d2", "bias_d3", "bias_d4"]:
                if bias_key not in params_dict:
                    params_dict[bias_key] = 1.0
            
            LOGGER.info(f"working on sample: {start_index + sub_sample_ind}")
            LOGGER.info(f"params_dict, {params_dict}")

            # if w0_fld + wa_fld > 0.0 then lets just skip this point
            if params_dict.get("w0_fld", -1) + params_dict.get("wa_fld", 0.0) > -1 / 3:
                LOGGER.info("Skipping point with w0_fld + wa_fld > -1/3")
                skipped_indices.append(sub_sample_ind)
                pbar.set_postfix({"success": len(cls_array), "failed": len(bad_indices), "skipped": len(skipped_indices)})
                continue
            # get the cls given the param values

            # try to get the Cells from thoery code, if this fails continue but print a warning with the error
            try:
                # if return sigma8 is true expect three outputs, otherwise two

                outputs = theory_code.get_theory_cls(
                    params_dict,
                    spectra,
                    path2wsp,
                    ellmax=ellmax,
                    precise=args.high_prec,
                    return_sigma8=args.return_sigma8,
                    path_desi="/cluster/work/refregier/alexree/model_independent_framework/data/desi_lrg_data/redshift_distributions",
                    l_limber=l_limber,
                    massless_neutrinos=args.massless_neutrinos,
                )

                # Unpack the results depending on whether return_sigma8 is True or False
                if args.return_sigma8:
                    cls_dict_binned, cls_dict_full, sigma8 = outputs
                else:
                    cls_dict_binned, cls_dict_full = outputs

                cls_array_realization = []

                for spec in spectra:
                    cls_array_realization.extend(cls_dict_binned[spec])

                cls_array_realization = np.array(cls_array_realization)

                cls_array.append(cls_array_realization)

                # add sigma8 at the end of the parameter array
                if args.return_sigma8:
                    params = np.append(params, sigma8)
                params_array.append(params)
                
                # Update progress bar with success count
                pbar.set_postfix({"success": len(cls_array), "failed": len(bad_indices), "skipped": len(skipped_indices)})

            except Exception as e:
                LOGGER.warning(
                    f"Could not get cls for index {index} and sub_sample {sub_sample_ind} with parameters {params_dict}"
                )
                LOGGER.warning(e)
                bad_indices.append(sub_sample_ind)
                pbar.set_postfix({"success": len(cls_array), "failed": len(bad_indices), "skipped": len(skipped_indices)})
                continue

        LOGGER.info(f"Saving cls for index {index}")
        LOGGER.info(f"Success: {len(cls_array)}, Failed: {len(bad_indices)}, Skipped: {len(skipped_indices)}")
        LOGGER.info(f"bad indices: {bad_indices}")
        LOGGER.info(f"skipped indices: {skipped_indices}")
        cls_array = np.array(cls_array)
        # save as a .npz file with the name cls_{index}.npz

        # save params array as a structured array to read in param names later
        if args.return_sigma8:
            parameters.append(
                {
                    "name": "sigma8",
                    "min": 0.4,
                    "max": 1.0,
                    "distribution": "uniform",
                }
            )
        params_array = np.array(
            params_array, dtype=[(parameter["name"], float) for parameter in parameters]
        )
        np.savez(scratch + f"/cls_{index}.npz", cls=cls_array, params=params_array)

        yield index


def merge(indices, args, *, buffer_rows: int = 1_000) -> None:
    """
    Collect the per-job .npz files into a single HDF5 file.

    Parameters
    ----------
    indices : iterable
        Job indices whose `cls_<index>.npz` files should be merged.
    args : list[str]
        Forwarded CLI arguments (same as in `main`).
    buffer_rows : int, optional
        Maximum number of rows kept in Python buffers per dataset before a flush.
        Lower this if you are very constrained in RAM.
    """
    (
        spectra,
        num_samps_per_index,
        n_gridpoints,
        parameters,
        prior_ranges,
        distributions,
        scratch,
        path2wsp,
        ellmax,
        _l_limber,
        args,
    ) = setup(args)

    # ------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------
    true_shape: dict[str, tuple] = {}  # trailing dims (excluding the row dim)
    true_dtype: dict[str, np.dtype] = {}
    buffers: dict[str, list] = defaultdict(list)
    offsets: dict[str, int] = defaultdict(int)
    dsets: dict[str, h5py.Dataset] = {}
    DATASETS = ["cls", "params"]

    TARGET_CHUNK_KB = 3000
    from hdf5plugin import Zstd

    CODEC = Zstd(clevel=2)

    def _require_once(h5: h5py.File, name: str, sample: np.ndarray) -> h5py.Dataset:
        """
        Create an extendible, chunked, compressed dataset `name` in `h5`,
        using the trailing shape and dtype of `sample` as the reference.
        """
        # Record reference layout for later consistency checks
        rows, *rest = sample.shape  # row dimension is extendible
        true_shape[name] = tuple(rest)  # empty tuple for 1-D arrays
        true_dtype[name] = sample.dtype

        # Derive a row count that yields ≈ TARGET_CHUNK_KB per chunk
        row_bytes = sample.dtype.itemsize * (np.prod(rest) or 1)
        chunk_rows = max(1, (TARGET_CHUNK_KB * 1024) // row_bytes)

        return h5.require_dataset(
            name,
            shape=(0, *rest),  # start with 0 rows
            maxshape=(None, *rest),  # unlimited along axis-0
            chunks=(chunk_rows, *rest),
            dtype=sample.dtype,
            **CODEC,  # inject chosen compression
        )

    def _flush(name: str) -> None:
        """Write the buffered rows (if any) to disk and clear the buffer."""
        if not buffers[name]:
            return
        data = np.concatenate(buffers[name], axis=0)
        dset = dsets[name]
        n_rows = data.shape[0]
        new_size = offsets[name] + n_rows
        dset.resize((new_size, *true_shape[name]))
        dset[offsets[name] : new_size, ...] = data
        offsets[name] += n_rows
        buffers[name].clear()

    h5_path = os.path.join(scratch, "total_data.h5")
    total_cls_rows = 0  # counter for total unique training data points

    with h5py.File(h5_path, "a", libver="latest") as h5:
        for idx in tqdm(indices, desc="merge"):
            npz_path = os.path.join(scratch, f"cls_{idx}.npz")
            try:
                with np.load(npz_path, mmap_mode="r") as z:
                    # first time: establish reference shapes/dtypes
                    if not dsets:
                        for name in DATASETS:
                            dsets[name] = _require_once(h5, name, z[name])

                    # consistency checks
                    skip = False
                    for name in DATASETS:
                        if (
                            z[name].shape[1:] != true_shape[name]
                            or z[name].dtype != true_dtype[name]
                        ):
                            LOGGER.warning(
                                f"Skip {npz_path}: {name} shape {z[name].shape}, "
                                f"dtype {z[name].dtype}; expected (*,{true_shape[name]}) {true_dtype[name]}"
                            )
                            skip = True
                            break
                    if skip:
                        continue

                    # buffer the arrays (copy detaches from mmap → stable RAM)
                    for name in DATASETS:
                        buffers[name].append(z[name].copy())
                        if sum(b.shape[0] for b in buffers[name]) >= buffer_rows:
                            _flush(name)

                    # Count the number of cls (training data points)
                    # Only count for one dataset to avoid double-counting, e.g., 'cls'
                    total_cls_rows += z["cls"].shape[0]

            except Exception as e:
                LOGGER.warning(f"Could not load {npz_path}: {e}")

        # final drain
        for name in DATASETS:
            _flush(name)

    LOGGER.info("Merge complete → %s", h5_path)
    LOGGER.info("Total unique training data points (cls rows): %d", total_cls_rows)
