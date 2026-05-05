"""
This creates a mask for the CMB data by simply combining the veto and common masks together
"""

import argparse

import healpy as hp
import numpy as np
import pymaster as nmt
from cosmic_toolbox import logger

from multiprobe_framework import utils

LOGGER = logger.get_logger(__name__)


def setup(args):
    parser = argparse.ArgumentParser()
    parser.add_argument("--nside", type=int, default=2048, help="The nside of the mask")

    parser.add_argument(
        "--path_cmb",
        type=str,
        default="/survey_data/data_planck_2018",
        help="The path to the CMB data",
    )

    parser.add_argument(
        "--verbosity",
        default="warning",
        type=str,
        action="store",
        help="Verbosity level",
    )

    parser.add_argument(
        "--path_out",
        type=str,
        default="/survey_data/data_planck_2018/masks_2048",
    )

    parser.add_argument(
        "--apodization_scale",
        type=float,
        default=1.0,
        help="The apodization scale",
    )

    args = parser.parse_args(args)
    nside = args.nside
    path_cmb = args.path_cmb
    path_out = args.path_out
    apodization_scale = args.apodization_scale

    # set up logger and print args
    logger.set_logger_level(LOGGER, str(args.verbosity))

    LOGGER.debug(
        "######################## Read in command "
        "line arguments as ############################"
    )
    LOGGER.debug(args)
    LOGGER.debug("####################################################")

    return nside, path_cmb, path_out, apodization_scale


def main(indices, args):
    nside, path_cmb, path_out, apodization_scale = setup(args)

    data_dir = utils.rel2realpath("../../combined_probes_data")
    path_out = data_dir + path_out

    LOGGER.info(f"path_out: {path_out}")

    path_mask_I = data_dir + path_cmb + "/COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits"
    path_mask_P = data_dir + path_cmb + "/COM_Mask_CMB-common-Mask-Pol_2048_R3.00.fits"
    path_mask_lens = data_dir + path_cmb + "/lensing_MV_data/mask.fits"

    # using the HM missing pixels in addition to the common mask this is what we use from the data
    path_misspix_I = (
        data_dir + path_cmb + "/COM_Mask_CMB-HM-Misspix-Mask-Int_2048_R3.00.fits"
    )
    path_misspix_P = (
        data_dir + path_cmb + "/COM_Mask_CMB-HM-Misspix-Mask-Pol_2048_R3.00.fits"
    )

    LOGGER.info("loading the masks")
    mask_I = hp.fitsfunc.read_map(path_mask_I)
    mask_P = hp.fitsfunc.read_map(path_mask_P)
    mask_lens = hp.fitsfunc.read_map(path_mask_lens)

    mask_misspix_I = hp.fitsfunc.read_map(path_misspix_I)
    mask_misspix_P = hp.fitsfunc.read_map(path_misspix_P)

    mask_I[mask_misspix_I == 0] = 0
    mask_P[mask_misspix_P == 0] = 0

    if nside != 2048:
        LOGGER.warning("downgrading the masks to nside = %d", nside)
        LOGGER.warning("This routine needs to be tested")
        mask_I = hp.pixelfunc.ud_grade(mask_I, nside)
        mask_P = hp.pixelfunc.ud_grade(mask_P, nside)
        mask_lens = hp.pixelfunc.ud_grade(mask_lens, nside)

    LOGGER.info("Apodizing the masks")
    mask_lensing_apodized = nmt.mask_apodization(
        mask_lens, apodization_scale, apotype="C1"
    )
    mask_I_apodized = nmt.mask_apodization(mask_I, apodization_scale, apotype="C1")
    mask_P_apodized = nmt.mask_apodization(mask_P, apodization_scale, apotype="C1")

    LOGGER.info("saving")
    np.save(
        path_out + f"/mask_lensing_nside{nside}_apo{apodization_scale}.npy",
        mask_lensing_apodized,
    )
    np.save(
        path_out + f"/mask_I_nside{nside}_apo{apodization_scale}.npy", mask_I_apodized
    )
    np.save(
        path_out + f"/mask_P_nside{nside}_apo{apodization_scale}.npy", mask_P_apodized
    )

    yield indices
