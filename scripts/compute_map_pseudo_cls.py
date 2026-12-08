"""
- This script takes in the maps produced by the pipeline and computes the pseudo-Cl's for each probe, adding the appropriate noise and mask.
These are stored in a HDF5 file to be read in to generate a covariance matrix or mock data vector as needed.
- It is required that you have already run the create_ufalcon_maps.py to get the input maps required and create_namaster_workspace.py
script to genreate the required Namaster workspace to compute the Psuedo Cl couplings.
- The code is parallelized such that each job index handles a new realization of the cosmogrid maps.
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
        "--masked",
        action="store_true",
        help="Whether to include the survey mask at the map level",
    )

    parser.add_argument(
        "--noise", action="store_true", help="Whether to include noise at the map level"
    )

    parser.add_argument(
        "--apodization_scale",
        type=float,
        default=1.0,
        help="The apodization scale of the mask",
    )

    parser.add_argument(
        "--path_wsp",
        type=str,
        default=None,
        help="The path to the wsp, supercedes the apodization scale determination of this if requested",
    )

    parser.add_argument(
        "--num",
        type=int,
        required=True,
        default=200,
        help="The number of realizations to be computed",
    )
    parser.add_argument(
        "--bmodes",
        action="store_true",
        help="Whether to compute the shear bmodes for a null test of the pipeline",
    )
    parser.add_argument(
        "--scratch",
        type=str,
        required=True,
        help="The scratch directory to store the intermediate files",
    )
    parser.add_argument("--nside", type=int, default=2048, help="The nside of the maps")

    parser.add_argument(
        "--noise_alone",
        action="store_true",
        help="Compute noise alone maps (useful for estimating noise bias)",
    )

    parser.add_argument(
        "--extra_piece",
        type=str,
        default="",
        help="Extra piece to add to the output filename",
    )

    parser.add_argument(
        "--replace_existing_data",
        action="store_true",
        help="Whether to replace existing data in a stored HDF5 file",
    )

    parser.add_argument(
        "--specified_output_fn",
        type=str,
        default=None,
        help="The specified output filename fr sue in replaceing data",
    )

    parser.add_argument(
        "--largebox",
        action="store_true",
        help="Whether to use the large box version of the maps",
    )

    args = parser.parse_args(args)
    spectra_subset = args.spectra_subset
    apodization_scale = args.apodization_scale
    num_reals = args.num
    scratch_directory = args.scratch
    nside = args.nside
    noise_alone = args.noise_alone

    #path_config = utils.rel2realpath(f"../../configs/pipeline_configs/{args.config}")
    path_config = '/cluster/work/refregier/lreymond/MG_multiprobe/modified_gravity_multiprobe/configs/pipeline_configs/config_fiducial_large_scales.yaml'
    config_loaded = utils.load_config(path_config)
    setup_dict = config_loaded["analysis_setup"]
    spectra = [sp for sp in setup_dict[args.spectra_subset]]

    # Set up the paths needed for the computations
    #data_dir = utils.rel2realpath("../../combined_probes_data")$
    data_dir = '/cluster/work/refregier/alexree/multiprobe_framework/combined_probes_data'
    path_output = '/cluster/work/refregier/lreymond/MG_multiprobe/UFalcon_cls'
    path_boss = data_dir + "/survey_data/data_boss_dr12/"
    path_kids = data_dir + f"/survey_data/data_kids_1000/compressed_catalogs_{nside}"
    path_cmb = data_dir + "/survey_data/data_planck_2018"
    path_act = data_dir + "/survey_data/ACT_dr6_lensing"
    path_maps = data_dir + f"/UFalcon_maps/cosmogrid_maps_{nside}/"

    if args.largebox:
        path_maps = "/cluster/work/refregier/alexree/model_independent_framework/data/ufalcon_maps_high_box"

    path_masks = data_dir + f"/masks/masks_{nside}"
    path_config = data_dir + args.config

    path_wsp = (
        args.path_wsp
        if args.path_wsp is not None
        else (
            data_dir
            + f"/masks/apodized_workspaces/pymaster_workspace_apodised_{apodization_scale}deg"
        )
    )

    # genreate the paths for outputting data (one is scratch where temporary files will be written by each job)
    Path(path_output).mkdir(parents=True, exist_ok=True)
    output_fn = (
        path_output
        + f"/{spectra_subset}_noise={args.noise}_masking={args.masked}_num_reals={num_reals}_apo{apodization_scale}_nside{nside}{args.extra_piece}.hdf5"
    )
    scratch_directory = (
        scratch_directory
        + f"/{spectra_subset}_noise={args.noise}_masking={args.masked}_num_reals={num_reals}_apo{apodization_scale}_nside{nside}{args.extra_piece}"
    )

    Path(scratch_directory).mkdir(parents=True, exist_ok=True)

    # finally for the probes where we must supplement the redshift reach of the simulations (limited to z=3.5 for the cosmogrid), load in theoretical
    # power spectra from CLASS to generate gaussian realisations of the ISW and kappa maps.
    path_class = (
        data_dir
        + "/survey_data/data_planck_2018/class_reduced_zrange_3p5/tt_pp_tp_cosmogrid.npz"
    )

    if args.largebox:
        # planck cosmology
        path_class = (
            data_dir
            + "/survey_data/data_planck_2018/class_reduced_zrange_3p5_planck_cosmo/tt_pp_tp_cosmogrid.npz"
        )
    class_reduced_cls = np.load(path_class)

    # print files in clasşs_reduced_cls
    for key in class_reduced_cls.files:
        LOGGER.info(f"key: {key}, value: {class_reduced_cls[key]}")

    Z_CUTS = [(tuple(item)) for item in setup_dict["KIDS_Z_CUTS"]]

    if args.nside == 1024:
        LOGGER.info("Using nside=1024 for the masks, the old setup")
        mask_paths_dict = {
            "g1": f"{path_masks}/kids_weight_{Z_CUTS[0][0]}-{Z_CUTS[0][1]}.npy",
            "g2": f"{path_masks}/kids_weight_{Z_CUTS[1][0]}-{Z_CUTS[1][1]}.npy",
            "g3": f"{path_masks}/kids_weight_{Z_CUTS[2][0]}-{Z_CUTS[2][1]}.npy",
            "g4": f"{path_masks}/kids_weight_{Z_CUTS[3][0]}-{Z_CUTS[3][1]}.npy",
            "g5": f"{path_masks}/kids_weight_{Z_CUTS[4][0]}-{Z_CUTS[4][1]}.npy",
            "l": f"{path_masks}/mask_lowz_G_nside{args.nside}_binary.npy",
            "c": f"{path_masks}/mask_cmass_G_nside{args.nside}_binary.npy",
            "t": f"{path_masks}/mask_planck_I_nside{args.nside}_apo_{apodization_scale}.npy",
            "k": f"{path_masks}/mask_planck_lensing_nside{args.nside}_apo_{apodization_scale}.npy",
            "ka": f"{path_masks}/mask_act_dr6_lensing_nside{args.nside}_apo_{apodization_scale}.npy",
        }

    if args.nside == 2048:
        LOGGER.info(
            "Using nside=2048 for the masks, this is the fiducial setup for the analysis"
        )
        mask_paths_dict = {
            "g1": f"{path_masks}/kids_weight_{Z_CUTS[0][0]}-{Z_CUTS[0][1]}.npy",
            "g2": f"{path_masks}/kids_weight_{Z_CUTS[1][0]}-{Z_CUTS[1][1]}.npy",
            "g3": f"{path_masks}/kids_weight_{Z_CUTS[2][0]}-{Z_CUTS[2][1]}.npy",
            "g4": f"{path_masks}/kids_weight_{Z_CUTS[3][0]}-{Z_CUTS[3][1]}.npy",
            "g5": f"{path_masks}/kids_weight_{Z_CUTS[4][0]}-{Z_CUTS[4][1]}.npy",
            "l": f"{path_masks}/mask_lowz_nside16384Down_to_nside{args.nside}.npy",
            "c": f"{path_masks}/mask_cmass_nside16384Down_to_nside{args.nside}.npy",
            "t": f"{path_masks}/mask_planck_I_nside{args.nside}_apo_{apodization_scale}.npy",
            "k": f"{path_masks}/mask_planck_lensing_nside{args.nside}_apo_{apodization_scale}.npy",
            "ka": f"{path_masks}/mask_act_dr6_lensing_v1_healpix_nside_{args.nside}.npy",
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
        path_boss,
        path_kids,
        path_cmb,
        path_act,
        path_wsp,
        class_reduced_cls,
        output_fn,
        data_dir,
        nside,
        noise_alone,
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
        path_boss,
        path_kids,
        path_cmb,
        path_act,
        path_wsp,
        class_reduced_cls,
        output_fn,
        data_dir,
        nside,
        noise_alone,
        args,
    ) = setup(args)

    apodization_scale = args.apodization_scale
    for index in indices:
        # we only have 200 cosmogrid signal fiducial realisations so need to loop over these with a modulo index
        modulo_200_index = index % 200
        run_no = index

        # for the large box we only have 90 realizations so we need to loop over these with a modulo index
        if args.largebox:
            modulo_200_index = index % 90
            run_no = index

        # DESI nbar hardcoded for now
        nbar_g_dict = {"bin_1": 81.9, "bin_2": 148.1, "bin_3": 162.4, "bin_4": 148.3}

        # Firstly lets load the required masks, maps and noise maps for the computation of the pseudo-Cl's
        maps_dict, masks_dict = covariance.load_ufalcon_maps(
            spectra,
            path_maps,
            mask_paths_dict,
            index,
            path_boss,
            path_kids,
            path_cmb,
            path_act,
            args.noise,
            args.masked,
            nside,
            noise_alone,
            apodization_scale,
            class_reduced_cls,
            modulo_200_index,
            run_no=run_no,
            nbar_g_dict=nbar_g_dict,
        )

        print("maps dict keys", maps_dict.keys())
        print("masks dict keys", masks_dict.keys())

        pw0, pw1 = hp.pixwin(nside=nside, pol=True)

        cls_dict = {}

        for spec in tqdm(spectra):
            LOGGER.info(
                f"============> compute cosmogrid spectra for run {run_no}, and spec {spec}."
            )
            LOGGER.info(f"============> masked = {args.masked}")
            LOGGER.info(f"============> noise = {args.noise}")

            cl_compute = covariance.compute_ufalcon_cls(
                spec,
                maps_dict,
                masks_dict,
                args.masked,
                nside,
                pw0,
                pw1,
                data_dir,
                path_wsp,
                class_reduced_cls,
            )

            LOGGER.info(f"SPEC:{spec}")
            LOGGER.info(f"cl_spec{cl_compute}")

            # if spec contains a "gg" then we have computed a shear-shear and we only store the first component of the output
            # i.e. the "ee" component unless compute_bmodes is set to True in which case we also store the "bb" component
            if "gg" in spec:
                cls_dict[spec] = cl_compute[0]
                if args.bmodes:
                    cls_dict[f"{spec}_bb"] = cl_compute[1]
            else:
                cls_dict[spec] = cl_compute

        spec_tot = []
        names_tot = []
        for spec in spectra:
            spec_tot.append(cls_dict[f"{spec}"])
            names_tot.append(spec)

        if args.bmodes:
            for spec in [sp for sp in setup_dict["wl"]]:
                spec_tot.append(cls_dict[f"{spec}_bb"])
                names_tot.append(f"{spec}_bb")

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
        path_boss,
        path_kids,
        path_cmb,
        path_act,
        path_wsp,
        class_reduced_cls,
        output_fn,
        data_dir,
        nside,
        noise_alone,
        args,
    ) = setup(args)

    for index in indices:
        if args.replace_existing_data:
            output_fn = args.specified_output_fn

        masked = args.masked
        num_reals = args.num
        LOGGER.info(f"NUM REALS: {args.num}")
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
                    n_bin = (
                        setup_dict[f"{spec}_n_bin"]
                        if masked == "True"
                        else npzfile[spec].shape[0]
                    )

                    utils.ensure_dataset_exists(f, spec, num_reals, n_bin)
                    if args.replace_existing_data:
                        # replace existing data initially with 0s in case any missing indices in the replace
                        f[spec][index] = np.zeros(n_bin)

                    utils.save_data_to_hdf5(f, spec, npzfile[spec], index)
