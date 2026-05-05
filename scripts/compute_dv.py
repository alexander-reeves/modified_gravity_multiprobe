"""
This file generates the data Cls for the entire pipeline. This has undergone many iterations and now uses the Psuedo Cl formalism facillitated by
NaMaster.
"""

import argparse
import os
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import pymaster as nmt
from cosmic_toolbox import logger
from filelock import FileLock

from multiprobe_framework import covariance, process_data, utils

LOGGER = logger.get_logger(__name__)


def rel2realpath(rel_path):
    path2script = Path(__file__).parent
    return str((path2script / rel_path).resolve())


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
        "--path_wsp",
        type=str,
        required=True,
        default="masks/apodized_workspaces/nside_2048/pymaster_workspace_apodised_1.0deg",
        help="The path to the workspaces for the mask",
    )

    parser.add_argument(
        "--bmodes",
        action="store_true",
        help="Whether to compute the shear bmodes for a null test of the pipeline",
    )

    parser.add_argument(
        "--apodization_scale",
        type=float,
        default=1.0,
        help="The apodization scale for the mask",
    )

    parser.add_argument(
        "--extra_piece",
        type=str,
        default="",
        help="Extra piece to add to the output filename",
    )

    parser.add_argument(
        "--no_pixwin",
        action="store_true",
        help="Whether to include the pixel window function in the analysis",
    )

    parser.add_argument(
        "--path_kids",
        type=str,
        default="survey_data/data_kids_1000/compressed_catalogs_2048",
        help="The path to the KIDS data",
    )

    parser.add_argument(
        "--path_boss",
        type=str,
        default="survey_data/data_boss_dr12",
        help="The path to the BOSS data",
    )

    parser.add_argument(
        "--path_cmb",
        type=str,
        default="survey_data/data_planck_2018",
        help="The path to the CMB data",
    )

    parser.add_argument(
        "--path_act",
        type=str,
        default="survey_data/ACT_dr6_lensing",
        help="The path to the CMB data",
    )

    parser.add_argument(
        "--nside",
        type=int,
        default=2048,
        help="The nside of the healpix maps",
    )

    parser.add_argument(
        "--no_desi_noise",
        default="False",
        action="store_true",
        help="Dont remvoe poisson noise from desi autos",
    )

    args = parser.parse_args(args)
    spectra_subset = args.spectra_subset
    bmodes = args.bmodes

    path_config = utils.rel2realpath(f"../../configs/pipeline_configs/{args.config}")
    config_loaded = utils.load_config(path_config)
    setup_dict = config_loaded["analysis_setup"]
    spectra = [sp for sp in setup_dict[args.spectra_subset]]

    # Set up the paths needed for the computations
    data_dir = utils.rel2realpath("../../combined_probes_data")
    path_output = data_dir + "/data_cls/"
    path_boss = os.path.join(data_dir, args.path_boss)
    path_kids = os.path.join(data_dir, args.path_kids)
    path_cmb = os.path.join(data_dir, args.path_cmb)
    path_act = os.path.join(data_dir, args.path_act)
    path_masks = data_dir + "/masks"
    path_wsp = data_dir + f"/{args.path_wsp}"
    path_desi = "/cluster/work/refregier/alexree/model_independent_framework/data/desi_lrg_data/maps_and_masks"

    print("path_wsp", path_wsp)

    apodization_scale = args.apodization_scale
    no_pixwin = args.no_pixwin
    nside = args.nside

    # genreate the paths for outputting data (one is scratch where temporary files will be written by each job)
    Path(path_output).mkdir(parents=True, exist_ok=True)
    output_fn = path_output + f"/{spectra_subset}{args.extra_piece}.hdf5"

    # set up logger and print args
    logger.set_logger_level(LOGGER, str(args.verbosity))

    LOGGER.debug(
        "######################## Read in command "
        "line arguments as ############################"
    )
    LOGGER.debug(args)
    LOGGER.debug("####################################################")

    return (
        spectra,
        setup_dict,
        output_fn,
        path_masks,
        path_boss,
        path_kids,
        path_cmb,
        path_act,
        path_desi,
        path_wsp,
        bmodes,
        apodization_scale,
        no_pixwin,
        nside,
        args,
    )


def main(indices, args, compute_bmodes="True"):
    (
        spectra,
        setup_dict,
        output_fn,
        path_masks,
        path_boss,
        path_kids,
        path_cmb,
        path_act,
        path_desi,
        path_wsp,
        bmodes,
        apodization_scale,
        no_pixwin,
        nside,
        args,
    ) = setup(args)

    for index in indices:
        if index > len(spectra):
            # raise an error due to too many indices being submitted
            # this is a common error that can occur when the number of indices is not checked
            LOGGER.error(
                f"You submitted too many indices for the number of spectra: index={index}"
            )
            raise ValueError(
                f"You submitted too many indices for the number of spectra: index={index}"
            )
            yield index

        # load data
        spec = spectra[index]
        LOGGER.info(f"PROCESSING DATA FOR====>{spec}")

        maps_dict, masks_dict, noise_dict, beam_dict = process_data.prepare_data(
            spec,
            path_masks,
            path_cmb,
            path_kids,
            path_boss,
            path_act,
            path_desi,
            nside,
            apodization_scale,
        )

        # if args.save_noise_dict:
        #     LOGGER.info("saving noise dict")
        #     # use pickle to save the noise dict
        #     with open(f"noise_dict_{spec}.pkl", "wb") as f:
        #         pickle.dump(noise_dict, f)

        specind_1, specind_2 = utils.get_specinds(spec)

        cls_dict = {}
        if spec == "kk":
            # Note in the final analysis use the official bandpowers but keep this for testing purposes
            ells = np.arange(setup_dict[f"{spec}_lmax"])[setup_dict[f"{spec}_lmin"] :]
            bpws, _ = covariance.return_bpws_covweight(
                ells,
                setup_dict[f"{spec}_lmin"],
                setup_dict[f"{spec}_lmax"],
                setup_dict[f"{spec}_n_bin"],
            )
            b = nmt.bins.NmtBin(
                nside=nside, bpws=bpws, ells=ells, weights=np.ones_like(ells), lmax=2999
            )

            # load minimum variance (MV) reconstruction lensing spectrum biases and quadratic estimator normalization
            # Method taken from Planck 2018 lensing paper

            nlkk = np.loadtxt(path_cmb + "/lensing_MV_sim/nlkk.dat")
            RDN0, N1, PS = nlkk[:, 1], nlkk[:, 3], nlkk[:, 4]

            # Estimated lensing convergence k̂ LM=1/2L(L+1)p̂ LM
            # (minimum-variance estimate from temperature and polarization, after mean-field subtraction).
            data_klm = hp.fitsfunc.read_alm(
                path_cmb + "/lensing_MV_data/MV/dat_klm.fits"
            )

            cl_data_klm = hp.sphtfunc.alm2cl(data_klm)

            cl_compute = cl_data_klm * 1 / setup_dict["kk_f_sky"] - RDN0 - N1 - PS
            cl_kk = b.bin_cell(np.array([cl_compute[0:3000]]))

            cls_dict[f"{spec}"] = cl_kk

        else:
            for value in beam_dict.values():
                if value is not None:
                    instrument_beam = value
                    break
                else:
                    instrument_beam = None

            if specind_1 == specind_2:
                noise_realization = noise_dict[specind_1]
            else:
                noise_realization = None

            if instrument_beam is not None:
                print("instrument beam", instrument_beam.shape)

            elif args.no_desi_noise:
                if specind_1[0] == "d":
                    noise_realization = None

            cl_compute = process_data.get_nmt_cl_data(
                spec,
                maps_dict[specind_1],
                maps_dict[specind_2],
                masks_dict[specind_1],
                masks_dict[specind_2],
                setup_dict,
                path_wsp,
                noise_realization=noise_realization,
                instrument_beam=instrument_beam,
                no_pixwin=no_pixwin,
                nside=nside,
            )

            cls_dict[f"{spec}"] = cl_compute

        # save the C_ells to a HDF5 file
        lock_path = f"{output_fn}.lock"
        print(f"spectra {spec}", cls_dict[spec])
        with FileLock(lock_path):
            with h5py.File(output_fn, "a") as f:
                if spec not in [sp for sp in setup_dict["wl"]]:
                    n_bin = setup_dict[f"{spec}_n_bin"]
                    utils.ensure_dataset_exists(f, spec, num_reals=None, n_bin=n_bin)
                    utils.save_data_to_hdf5(f, spec, cls_dict[spec], index=None)
                else:
                    LOGGER.info("saving E-modes")
                    n_bin = setup_dict[f"{spec}_n_bin"]
                    utils.ensure_dataset_exists(f, spec, num_reals=None, n_bin=n_bin)
                    utils.save_data_to_hdf5(f, spec, cls_dict[spec][0], index=None)

                    if bmodes:
                        LOGGER.info("saving B-modes")
                        n_bin = setup_dict[f"{spec}_n_bin"]
                        utils.ensure_dataset_exists(
                            f, spec + "_bmodes", num_reals=None, n_bin=n_bin
                        )
                        utils.save_data_to_hdf5(
                            f, spec + "_bmodes", cls_dict[spec][1], index=None
                        )

        yield index
