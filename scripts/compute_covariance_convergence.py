"""
- This script takes in the maps produced by the pipeline and computes the pseudo-Cl's for each probe, adding the appropriate noise and mask.
These are stored in a HDF5 file to be read in to generate a covariance matrix or mock data vector as needed.
- It is required that you have already run the create_ufalcon_maps.py to get the input maps required and create_namaster_workspace.py
script to genreate the required Namaster workspace to compute the Psuedo Cl couplings.
- The code is parallelized such that each job index handles a new realization of the cosmogrid maps.
"""

import argparse
import pickle
from pathlib import Path

import h5py
import numpy as np
from cosmic_toolbox import logger

from multiprobe_framework import utils

LOGGER = logger.get_logger(__name__)


def setup(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spectra_subset",
        type=str,
        default="ufalcon_spectra",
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
        "--num_samples",
        type=int,
        required=True,
        default=200,
        help="The number of sample points at which the covariance should be computed",
    )

    parser.add_argument(
        "--ufalcon_database",
        type=str,
        required=True,
        help="The database containing the ufalcon cls",
    )

    parser.add_argument(
        "--name", type=str, required=True, help="The name of the output file"
    )

    parser.add_argument(
        "--scratch",
        type=str,
        required=True,
        help="The scratch directory to store the intermediate files",
    )

    args = parser.parse_args(args)
    num_samples = args.num_samples
    scratch_directory = args.scratch

    path_config = utils.rel2realpath(f"../../configs/pipeline_configs/{args.config}")
    config_loaded = utils.load_config(path_config)
    setup_dict = config_loaded["analysis_setup"]
    spectra = [sp for sp in setup_dict[args.spectra_subset]]

    # Set up the paths needed for the computations
    data_dir = utils.rel2realpath("../../combined_probes_data")
    path_output = data_dir + "/covariance_convergence/"
    path_config = data_dir + args.config

    # genreate the paths for outputting data (one is scratch where temporary files will be written by each job)
    Path(path_output).mkdir(parents=True, exist_ok=True)
    output_fn = path_output + f"/convergence_{args.name}.pkl"
    scratch_directory = scratch_directory + f"/convergence_{args.name}"

    Path(scratch_directory).mkdir(parents=True, exist_ok=True)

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
        data_dir,
        path_config,
        output_fn,
        num_samples,
        args.ufalcon_database,
        scratch_directory,
    )


def main(indices, args):
    (
        setup_dict,
        spectra,
        path_output,
        data_dir,
        path_config,
        output_fn,
        num_samples,
        ufalcon_database,
        scratch_directory,
    ) = setup(args)

    with h5py.File(ufalcon_database, mode="r") as f:
        cl_tot = []
        for j in range(0, 2000):
            cl_realisation = []
            for spec in spectra:
                cl_realisation.extend(f[spec][j])
            cl_tot.append(cl_realisation)
        cl_tot = np.array(cl_tot)
        idx = np.argwhere(np.all(np.abs(cl_tot[:, ...]) == 0, axis=1))
        cl_full = np.delete(cl_tot, idx, axis=0)

    actual_no_cls = cl_full.shape[0]
    LOGGER.info(f"ACTUAL NUMBER OF CLS: {actual_no_cls}")
    sample_points = np.linspace(2, actual_no_cls, num=num_samples).astype(int)

    for index in indices:
        LOGGER.info(f"Processing index {index}")
        # we only have 200 cosmogrid signal fiducial realisations so need to loop over these with a modulo index
        number_of_realizations = sample_points[index]

        with h5py.File(ufalcon_database, mode="r") as f:
            cl_tot = []
            for j in range(0, number_of_realizations):
                cl_realisation = []
                for spec in spectra:
                    cl_realisation.extend(f[spec][j])
                cl_tot.append(cl_realisation)
            cl_tot = np.array(cl_tot)
            idx = np.argwhere(np.all(np.abs(cl_tot[:, ...]) == 0, axis=1))
            cl_full = np.delete(cl_tot, idx, axis=0)

        cov = np.cov(cl_full.T)

        output_fn = scratch_directory + f"/cov_{index}.npy"
        np.save(output_fn, cov)

        yield index


def merge(indices, args):
    (
        setup_dict,
        spectra,
        path_output,
        data_dir,
        path_config,
        output_fn,
        num_samples,
        ufalcon_database,
        scratch_directory,
    ) = setup(args)

    covs = {}
    for index in indices:
        output_fn_i = scratch_directory + f"/covariance_{index}.npy"
        covs[index] = np.load(output_fn_i)

    # save dictionary to file
    with open(output_fn, "wb") as f:
        pickle.dump(covs, f)
