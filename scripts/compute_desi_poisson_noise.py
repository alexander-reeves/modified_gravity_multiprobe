"""
- This script create masked poisson noise simulations of the DESI LRG footprint to estimate the bias
"""

import argparse
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
from cosmic_toolbox import logger
from filelock import FileLock
from tqdm import tqdm

from multiprobe_framework import covariance, utils

LOGGER = logger.get_logger(__name__)


def setup(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spectra_subset",
        type=str,
        default="desi_lrgs",
        help="The subset of spectra to be used for the analysis",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_fiducial.yaml",
        help="The configuration file to be used for the analysis",
    )
    parser.add_argument(
        "--verbosity",
        default="warning",
        type=str,
        action="store",
        help="Verbosity level",
    )

    parser.add_argument(
        "--masked",
        action="store_true",
        help="Whether to include the survey mask at the map level",
    )

    parser.add_argument(
        "--noise", action="store_true", help="Whether to include noise at the map level"
    )

    parser.add_argument(
        "--scratch",
        type=str,
        required=True,
        help="The scratch directory to store the intermediate files",
    )
    parser.add_argument("--nside", type=int, default=2048, help="The nside of the maps")

    parser.add_argument(
        "--extra_piece",
        type=str,
        default="",
        help="Extra piece to add to the output filename",
    )

    parser.add_argument(
        "--largebox",
        action="store_true",
        help="Whether to use the large box version of the maps",
    )

    args = parser.parse_args(args)
    spectra_subset = args.spectra_subset
    scratch_directory = args.scratch
    nside = args.nside

    path_config = utils.rel2realpath(f"../../configs/pipeline_configs/{args.config}")
    config_loaded = utils.load_config(path_config)
    setup_dict = config_loaded["analysis_setup"]
    spectra = [sp for sp in setup_dict[args.spectra_subset]]

    # Set up the paths needed for the computations
    data_dir = utils.rel2realpath("../../combined_probes_data")
    path_output = data_dir + "/UFalcon_cls/"
    path_maps = data_dir + f"/UFalcon_maps/cosmogrid_maps_{nside}/"

    if args.largebox:
        path_maps = "/cluster/work/refregier/alexree/model_independent_framework/data/ufalcon_maps_high_box"

    path_masks = data_dir + f"/masks/masks_{nside}"
    path_config = data_dir + args.config

    # genreate the paths for outputting data (one is scratch where temporary files will be written by each job)
    Path(path_output).mkdir(parents=True, exist_ok=True)
    output_fn = (
        path_output
        + f"/poisson_noise_{spectra_subset}_noise={args.noise}_masking={args.masked}_nside{nside}{args.extra_piece}.hdf5"
    )
    scratch_directory = (
        scratch_directory
        + f"/poisson_noise_{spectra_subset}_noise={args.noise}_masking={args.masked}_nside{nside}{args.extra_piece}"
    )

    Path(scratch_directory).mkdir(parents=True, exist_ok=True)

    if args.nside == 2048:
        LOGGER.info(
            "Using nside=2048 for the masks, this is the fiducial setup for the analysis"
        )
        mask_paths_dict = {
            "d1": f"{path_masks}/desi_lrg_mask_nside_{args.nside}_bin1_binary.npy",
            "d2": f"{path_masks}/desi_lrg_mask_nside_{args.nside}_bin2_binary.npy",
            "d3": f"{path_masks}/desi_lrg_mask_nside_{args.nside}_bin3_binary.npy",
            "d4": f"{path_masks}/desi_lrg_mask_nside_{args.nside}_bin4_binary.npy",
        }
    # set up logger and print args
    logger.set_logger_level(LOGGER, str(args.verbosity))

    LOGGER.debug(
        "######################## Read in command "
        "line arguments as ############################"
    )
    LOGGER.debug(args)
    LOGGER.debug("####################################################")

    return (
        setup_dict,
        spectra,
        path_output,
        scratch_directory,
        mask_paths_dict,
        path_maps,
        output_fn,
        data_dir,
        nside,
        args,
    )


def main(indices, args):
    (
        setup_dict,
        spectra,
        path_output,
        scratch_directory,
        mask_paths_dict,
        path_maps,
        output_fn,
        data_dir,
        nside,
        args,
    ) = setup(args)

    mask_dict = {key: np.load(mask_paths_dict[key]) for key in mask_paths_dict.keys()}
    for index in indices:
        run_no = index

        # DESI nbar hardcoded for now - taken from table 1 of Noah paper
        nbar_g_dict = {"d1": 81.9, "d2": 148.1, "d3": 162.4, "d4": 148.3}

        # Firstly lets create a DESI poisson noise map for each of the 4 bins
        poisson_cls = {}
        pw0, pw1 = hp.pixwin(nside=nside, pol=True)
        for spec in spectra:
            specind_1, specind_2 = utils.get_specinds(spec)
            poisson_map = covariance.poisson_galaxy_counts(
                mask_dict[specind_1], nbar_g_dict[specind_1], nside, seed_no=run_no
            )

            cls = hp.anafast(poisson_map * mask_dict[specind_1])
            poisson_cls[spec] = cls  # no pixwin correction for shot noise

        spec_tot = []
        names_tot = []
        for spec in spectra:
            spec_tot.append(poisson_cls[f"{spec}"])
            names_tot.append(spec)

        np.savez(
            scratch_directory + f"/cls_{index}.npz",
            **{name: value for name, value in zip(names_tot, spec_tot)},
        )

        yield index


def merge(indices, args):
    (
        setup_dict,
        spectra,
        path_output,
        scratch_directory,
        mask_paths_dict,
        path_maps,
        output_fn,
        data_dir,
        nside,
        args,
    ) = setup(args)

    for index in tqdm(indices):
        print("HIII")

        LOGGER.info(f"Processing merge index {index}")

        try:
            npzfile = utils.check_and_load_npz_file(scratch_directory, index)
        except Exception as e:
            LOGGER.error(f"Error loading npz file for index {index} with error {e}")
            continue

        lock_path = f"{output_fn}.lock"
        with FileLock(lock_path):
            with h5py.File(output_fn, "a") as f:
                for spec in npzfile.files:
                    # if spec is all zeros or NaN stop and continue
                    if np.all(np.isnan(npzfile[spec])) or np.all(npzfile[spec] == 0):
                        LOGGER.warning(
                            f"Skipping {spec} for index {index} as it is all zeros or NaN"
                        )
                        continue
                    n_bin = 3 * args.nside

                    print("NBIN", n_bin)

                    utils.ensure_dataset_exists(f, spec, num_reals=2000, n_bin=n_bin)
                    utils.save_data_to_hdf5(f, spec, npzfile[spec], index)
