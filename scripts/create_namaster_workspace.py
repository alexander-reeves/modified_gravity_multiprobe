"""
Create a NaMaster workspace for the different masks and mask combiantions in the pipeline.
"""
import argparse
import os

import healpy as hp
import numpy as np
import pymaster as nmt
from astropy.io import fits
from cosmic_toolbox import logger

from multiprobe_framework import covariance, utils

LOGGER = logger.get_logger(__name__)


def setup(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apodization_scale", type=float, default=1.0, help="The apodization scale"
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Whether to save the workspaces for each probe",
    )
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
        "--path_config",
        type=str,
        required=True,
        help="The path to the configuration file",
    )

    parser.add_argument(
        "--extra_name",
        type=str,
        default="",
        help="Extra name to add to the workspace file",
    )

    parser.add_argument(
        "--nside",
        type=int,
        default=2048,
        help="The resolution of the healpix maps",
    )

    parser.add_argument(
        "--no_pixwin",
        action="store_true",
        help="Whether to not apply the pixel window function",
    )

    parser.add_argument(
        "--lmax",
        type=int,
        default=6500,
        help="The maximum ell value to compute the workspace",
    )

    args = parser.parse_args(args)
    path_config = args.path_config
    config_loaded = utils.load_config(path_config)

    setup_dict = config_loaded["analysis_setup"]
    spectra = [sp for sp in setup_dict[args.spectra_subset]]
    apodization_scale = args.apodization_scale

    # set up logger and print args
    logger.set_logger_level(LOGGER, str(args.verbosity))

    LOGGER.debug(
        "######################## Read in command "
        "line arguments as ############################"
    )
    LOGGER.debug(args)
    LOGGER.debug("####################################################")

    return spectra, setup_dict, apodization_scale, args


def main(indices, args):
    spectra, setup_dict, apodization_scale, args = setup(args)

    #data_dir = utils.rel2realpath("../../combined_probes_data")
    data_dir = '/cluster/work/refregier/alexree/multiprobe_framework/combined_probes_data'
    path_masks = data_dir + "/masks"

    LOGGER.info("setting up the beams")

    pw0_nmt, pw1_nmt = hp.pixwin(args.nside, pol=True)
    beam = {}
    beam[0] = pw0_nmt
    beam[2] = pw1_nmt

    if args.no_pixwin:
        beam[0] = None
        beam[2] = None

    with fits.open(
        data_dir
        + "/survey_data/data_planck_2018/COM_CMB_IQU-commander_2048_R3.00_full.fits"
    ) as hdul:
        w_beam_I = hdul[2].data["INT_BEAM"][: 3 * setup_dict["nside"]]

    LOGGER.info("Setting up the masks for the workspace creation")

    Z_CUTS = [(tuple(item)) for item in setup_dict["KIDS_Z_CUTS"]]

    if args.nside == 1024:
        LOGGER.info("Using nside=1024 for the masks, the old setup")
        mask_paths = {
            "g1": f"{path_masks}/masks_1024/kids_weight_{Z_CUTS[0][0]}-{Z_CUTS[0][1]}.npy",
            "g2": f"{path_masks}/masks_1024/kids_weight_{Z_CUTS[1][0]}-{Z_CUTS[1][1]}.npy",
            "g3": f"{path_masks}/masks_1024/kids_weight_{Z_CUTS[2][0]}-{Z_CUTS[2][1]}.npy",
            "g4": f"{path_masks}/masks_1024/kids_weight_{Z_CUTS[3][0]}-{Z_CUTS[3][1]}.npy",
            "g5": f"{path_masks}/masks_1024/kids_weight_{Z_CUTS[4][0]}-{Z_CUTS[4][1]}.npy",
            "l": f"{path_masks}/masks_1024/mask_lowz_G_nside{args.nside}_binary.npy",
            "c": f"{path_masks}/masks_1024/mask_cmass_G_nside{args.nside}_binary.npy",
            "t": f"{path_masks}/masks_1024/apodized_masks/mask_planck_I_nside{args.nside}_apo_{apodization_scale}deg.npy",
            "k": f"{path_masks}/masks_1024/apodized_masks/mask_planck_lensing_nside{args.nside}_apo_{apodization_scale}deg.npy",
        }

    if args.nside == 2048:
        LOGGER.info(
            "Using nside=2048 for the masks, this is the fiducial setup for the analysis"
        )
        mask_paths = {
            "g1": f"{path_masks}/masks_2048/kids_weight_{Z_CUTS[0][0]}-{Z_CUTS[0][1]}.npy",
            "g2": f"{path_masks}/masks_2048/kids_weight_{Z_CUTS[1][0]}-{Z_CUTS[1][1]}.npy",
            "g3": f"{path_masks}/masks_2048/kids_weight_{Z_CUTS[2][0]}-{Z_CUTS[2][1]}.npy",
            "g4": f"{path_masks}/masks_2048/kids_weight_{Z_CUTS[3][0]}-{Z_CUTS[3][1]}.npy",
            "g5": f"{path_masks}/masks_2048/kids_weight_{Z_CUTS[4][0]}-{Z_CUTS[4][1]}.npy",
            "l": f"{path_masks}/masks_2048/mask_lowz_nside16384Down_to_nside{args.nside}.npy",
            "c": f"{path_masks}/masks_2048/mask_cmass_nside16384Down_to_nside{args.nside}.npy",
            "t": f"{path_masks}/masks_2048/mask_planck_I_nside{args.nside}_apo_{apodization_scale}.npy",
            "k": f"{path_masks}/masks_2048/mask_planck_lensing_nside{args.nside}_apo_{apodization_scale}.npy",
            "ka": f"{path_masks}/masks_2048/mask_act_dr6_lensing_v1_healpix_nside_{args.nside}.npy",
            "d1": f"{path_masks}/masks_2048/desi_lrg_mask_nside_{args.nside}_bin1_binary.npy",
            "d2": f"{path_masks}/masks_2048/desi_lrg_mask_nside_{args.nside}_bin2_binary.npy",
            "d3": f"{path_masks}/masks_2048/desi_lrg_mask_nside_{args.nside}_bin3_binary.npy",
            "d4": f"{path_masks}/masks_2048/desi_lrg_mask_nside_{args.nside}_bin4_binary.npy",
        }

    masks = {key: np.load(path) for key, path in mask_paths.items()}

    #pymaster_workspace_output_path = (
    #    path_masks
    #    + f"/apodized_workspaces/nside_{args.nside}/pymaster_workspace_apodised_{apodization_scale}deg{args.extra_name}"
    #)

    pymaster_workspace_output_path = (
        "/cluster/work/refregier/lreymond/MG_multiprobe/modified_gravity_multiprobe"
        + f"/apodized_workspaces/nside_{args.nside}/pymaster_workspace_apodised_{apodization_scale}deg{args.extra_name}"
    )
    
    if not os.path.exists(pymaster_workspace_output_path):
        os.makedirs(pymaster_workspace_output_path)

    for index in indices:
        spec = spectra[index]
        specind_1, specind_2 = utils.get_specinds(spec)

        # if spec in ["tt", "te", "ee"]:
        #     LOGGER.warning(
        #         "cannot compute the analytic covariance matrix for CMB primary"
        #     )
        #     yield index

        # else:
        mask_1 = masks[specind_1]
        mask_2 = masks[specind_2]

        LOGGER.info("MASK 1 shape: " + str(mask_1.shape))
        LOGGER.info("MASK 2 shape: " + str(mask_2.shape))
        LOGGER.info(f"Expected shape: {hp.pixelfunc.nside2npix(args.nside)}")

        f1, f2 = covariance.create_nmt_fields(
            specind_1, specind_2, mask_1, mask_2, beam, w_beam_I, lmax=args.lmax
        )

        ellmin, ellmax = setup_dict[f"{spec}_lmin"], setup_dict[f"{spec}_lmax"]
        ells = np.arange(3000)
        if spec != "tt":
            bpws, weights = covariance.return_bpws_covweight(
                ells, ellmin, ellmax, setup_dict[f"{spec}_n_bin"]
            )
        else:
            bpws, weights = covariance.return_bpws_covweight(
                ells, ellmin, ellmax, setup_dict[f"{spec}_n_bin"], method="linear"
            )

        b = nmt.bins.NmtBin(
            bpws=bpws,
            ells=ells,
            weights=weights,
            lmax=args.lmax,
        )

        w = nmt.NmtWorkspace()

        w.compute_coupling_matrix(f1, f2, b)

        w.write_to(
            os.path.join(
                pymaster_workspace_output_path, f"pymaster_workspace_{spec}.fits"
            )
        )

        LOGGER.info(f"Workspace for {spec} has been created")

        yield index
