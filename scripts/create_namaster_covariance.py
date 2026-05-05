"""
Create a NaMaster covariance workspace for a given set of spectra. This also computes the gaussian covariance for a quick comparison.
"""

import argparse
import os
import pickle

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
    parser.add_argument("--nside", type=int, default=2048, help="The nside of the mask")
    parser.add_argument(
        "--config",
        type=str,
        default="config_fiducial.yaml",
        help="The configuration file to be used for the analysis",
    )
    parser.add_argument(
        "--lmax_cw",
        default=3000,
        type=int,
        action="store",
        help="The maximum ell value for the coupling coefficients",
    )
    parser.add_argument(
        "--lmax_noise",
        default=1800,
        type=int,
        action="store",
        help="The maximum ell value for the noise power spectra (must be higher than lmax_cw)",
    )
    parser.add_argument(
        "--verbosity",
        default="warning",
        type=str,
        action="store",
        help="Verbosity level",
    )

    parser.add_argument(
        "--high_box",
        action="store_true",
        help="Whether to use the high box for the analysis",
    )

    args = parser.parse_args(args)
    path_config = utils.rel2realpath(f"../../configs/pipeline_configs/{args.config}")
    config_loaded = utils.load_config(path_config)

    # load the config, apodization scale and get the list of spectra to be used
    setup_dict = config_loaded["analysis_setup"]
    cosmogrid_fiducial_params = config_loaded["cosmogrid_fiducial"]
    if args.high_box:
        cosmogrid_fiducial_params = config_loaded["cosmogrid_fiducial_highbox"]

    spectra = [sp for sp in setup_dict[args.spectra_subset]]
    apodization_scale = args.apodization_scale
    lmax_cw = args.lmax_cw
    lmax_noise = args.lmax_noise
    nside = args.nside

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
        apodization_scale,
        spectra,
        args,
        cosmogrid_fiducial_params,
        lmax_cw,
        lmax_noise,
        nside,
    )


def main(indices, args):
    (
        spectra,
        setup_dict,
        apodization_scale,
        spectra,
        args,
        cosmogrid_fiducial_params,
        lmax_cw,
        lmax_noise,
        nside,
    ) = setup(args)

    data_dir = utils.rel2realpath("../../combined_probes_data")
    path_masks = data_dir + "/masks"

    LOGGER.info("setting up the beams")

    pw0_nmt, pw1_nmt = hp.pixwin(nside, pol=True)
    beam = {}
    beam[0] = pw0_nmt
    beam[2] = pw1_nmt

    with fits.open(
        data_dir
        + "/survey_data/data_planck_2018/COM_CMB_IQU-commander_2048_R3.00_full.fits"
    ) as hdul:
        w_beam_I = hdul[2].data["INT_BEAM"][:3072]

    LOGGER.info("Setting up the masks and noise terms for the covariance matrix")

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
    pymaster_workspace_path = (
        path_masks
        + f"/apodized_workspaces/nside_{args.nside}/pymaster_workspace_apodised_{apodization_scale}deg"
    )

    noise_l = np.load(
        data_dir + f"/survey_data/data_boss_dr12/poisson_{args.nside}/lowz_poisson.npy"
    ) / np.mean(masks["l"] ** 2)  # weighting as not full sky noise
    noise_c = np.load(
        data_dir + f"/survey_data/data_boss_dr12/poisson_{args.nside}/cmass_poisson.npy"
    ) / np.mean(masks["c"] ** 2)
    noise_k = np.loadtxt(
        data_dir + "/survey_data/data_planck_2018/lensing_MV_data/MV/nlkk.txt"
    )[:, 1][0:3001]

    # t noise is in D_ell transform this to C_ell and take an average over the pm values
    noise_t_file = np.loadtxt(
        data_dir + "/survey_data/data_planck_2018/COM_PowerSpect_CMB-TT-full_R3.01.txt"
    )
    ells_t = noise_t_file[:, 0]
    noise_t = (
        (noise_t_file[:, 2] + noise_t_file[:, 3])
        / 2
        * 2
        * np.pi
        / ((ells_t) * (ells_t + 1))
    )
    noise_t = noise_t[0:3001] * 1e-12  # transform units to k^2

    path_desi = "/cluster/work/refregier/alexree/model_independent_framework/data/desi_lrg_data/maps_and_masks"
    noise_d1 = np.load(path_desi + "/cl_poisson_nside_2048_bin1.npy")[0:3001]
    noise_d2 = np.load(path_desi + "/cl_poisson_nside_2048_bin2.npy")[0:3001]
    noise_d3 = np.load(path_desi + "/cl_poisson_nside_2048_bin3.npy")[0:3001]
    noise_d4 = np.load(path_desi + "/cl_poisson_nside_2048_bin4.npy")[0:3001]

    noise_ka = np.loadtxt(
        "/cluster/work/refregier/alexree/local_packages/upanda/src/UPanda/likelihoods/data/act_dr6_lensing/n0mv_fiducial_lmin600_lmax3000_Lmin0_Lmax4000.txt"
    )
    noise_ka = noise_ka[1][0:3001]

    # Get the shear noise from the dictionary and with the <w^2> weighting
    # See Sect. 2.5.2 eqt. 2.32 in https://arxiv.org/abs/2010.09717
    # use nside=1024 for this noise calculation
    if nside == 1024:
        with open(data_dir + "/survey_data/data_kids_1000/noise_dict", "rb") as f:
            noise_shear_dict = pickle.load(f)
        noise_g1 = noise_shear_dict["gg_11"] / np.mean(masks["g1"] ** 2)
        noise_g2 = noise_shear_dict["gg_22"] / np.mean(masks["g2"] ** 2)
        noise_g3 = noise_shear_dict["gg_33"] / np.mean(masks["g3"] ** 2)
        noise_g4 = noise_shear_dict["gg_44"] / np.mean(masks["g4"] ** 2)
        noise_g5 = noise_shear_dict["gg_55"] / np.mean(masks["g5"] ** 2)
    elif nside == 2048:
        with open(
            data_dir
            + "/survey_data/data_kids_1000/noise_dict_2048/noise_dict_analytic",
            "rb",
        ) as f:
            noise_shear_dict = pickle.load(f)
        noise_g1 = (
            noise_shear_dict[0] * np.ones(args.lmax_noise) / np.mean(masks["g1"] ** 2)
        )
        noise_g2 = (
            noise_shear_dict[1] * np.ones(args.lmax_noise) / np.mean(masks["g2"] ** 2)
        )
        noise_g3 = (
            noise_shear_dict[2] * np.ones(args.lmax_noise) / np.mean(masks["g3"] ** 2)
        )
        noise_g4 = (
            noise_shear_dict[3] * np.ones(args.lmax_noise) / np.mean(masks["g4"] ** 2)
        )
        noise_g5 = (
            noise_shear_dict[4] * np.ones(args.lmax_noise) / np.mean(masks["g5"] ** 2)
        )

    # Create the noise_dict dictionary
    noise_dict = {
        "l": noise_l,
        "c": noise_c,
        "k": noise_k,
        "t": noise_t,
        "g1": noise_g1,
        "g2": noise_g2,
        "g3": noise_g3,
        "g4": noise_g4,
        "g5": noise_g5,
        "d1": noise_d1,
        "d2": noise_d2,
        "d3": noise_d3,
        "d4": noise_d4,
        "ka": noise_ka,
    }

    pymaster_covmat_workspace_output_path = (
        data_dir
        + f"/analytic_covariance/nside_{args.nside}/pymaster_covmat_workspace_{apodization_scale}deg"
    )

    # if the output path does not exist, create it
    if not os.path.exists(pymaster_covmat_workspace_output_path):
        os.makedirs(pymaster_covmat_workspace_output_path)

    LOGGER.info("set up completed. Now computing the covariance matrix workspace")

    for index in indices:
        spec = spectra[index]
        specind_1, specind_2 = utils.get_specinds(spec)
        specind_tot = specind_1 + specind_2

        if specind_tot in ["tt", "te", "ee"]:
            LOGGER.warning(
                "cannot compute the analytic covariance matrix for CMB primary"
            )
            yield index

        mask_1 = masks[specind_1]
        mask_2 = masks[specind_2]

        LOGGER.info(f"computing the covariance matrix for {specind_1} and {specind_2}")

        # create nmt files
        f1, f2 = covariance.create_nmt_fields(
            specind_1, specind_2, mask_1, mask_2, beam, w_beam_I, lmax=lmax_cw
        )
        cw = nmt.NmtCovarianceWorkspace()
        cw.compute_coupling_coefficients(f1, f2)

        # If save is set save this covariance workspace
        if args.save:
            LOGGER.info(f"saving the workspace for {specind_1} and {specind_2}")
            cw.write_to(
                pymaster_covmat_workspace_output_path
                + f"/pymaster_covmat_workspace_{spec}.fits"
            )

        # Read the required mask workspace for making the covmat
        w = nmt.NmtWorkspace()
        w.read_from(
            os.path.join(pymaster_workspace_path, f"pymaster_workspace_{spec}.fits")
        )

        # Finally compute the diagonal covariance matrix using NaMaster a la https://arxiv.org/abs/2010.09717

        theta_dict = {
            "h": cosmogrid_fiducial_params["h"],
            "omega_b": cosmogrid_fiducial_params["Ob"]
            * cosmogrid_fiducial_params["h"] ** 2,
            "omega_cdm": cosmogrid_fiducial_params["Oc"]
            * cosmogrid_fiducial_params["h"] ** 2,
            "sigma8": cosmogrid_fiducial_params["s8"],
            "ns": cosmogrid_fiducial_params["ns"],
            "tau_reio": cosmogrid_fiducial_params["tau"],
            "m_nu": cosmogrid_fiducial_params["m_nu"],
        }

        path_desi_nz = "/cluster/work/refregier/alexree/model_independent_framework/data/desi_lrg_data/redshift_distributions"

        covar_term = covariance.compute_covariance_term(
            spec,
            specind_1,
            specind_2,
            theta_dict,
            lmax_noise,
            lmax_cw,
            cw,
            w,
            setup_dict,
            pymaster_workspace_path,
            noise_dict,
            path_desi=path_desi_nz,
        )

        np.save(
            pymaster_covmat_workspace_output_path + f"/covariance_analytic_{spec}.npy",
            covar_term,
        )

        yield index
