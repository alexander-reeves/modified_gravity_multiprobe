import argparse
import os
import zipfile

import astropy
import numpy as np
import yaml
from astropy.cosmology import FlatLambdaCDM
from cosmic_toolbox import logger
from UFalcon import construct_maps

from multiprobe_framework import utils

LOGGER = logger.get_logger(__name__)


def setup(args):
    # the path where the compressed lightcone sims are stored
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--high_mnu", action="store_true", help="A high neutrino mass cosmology"
    )
    parser.add_argument(
        "--out_dir", type=str, help="The output directory where to store the maps"
    )

    parser.add_argument(
        "--nside", type=int, default=2048, help="The nside of the healpix maps"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config_fiducial.yaml",
        help="The ufalcon config file",
    )

    parser.add_argument(
        "--map_type",
        type=str,
        nargs="+",
        default=["delta", "kappa_shear", "kappa_cmb", "isw"],
        help="The type of maps to generate",
    )

    parser.add_argument(
        "--verbosity",
        default="warning",
        type=str,
        action="store",
        help="Verbosity level",
    )

    args = parser.parse_args(args)
    high_mnu = args.high_mnu
    out_dir = args.out_dir
    nside = args.nside
    map_type = args.map_type

    dirpath = utils.rel2realpath(
        "../combined_probes_data/cosmo_grid_sims/fiducial/cosmo_fiducial/"
    )

    if high_mnu:
        LOGGER.info("Using high mnu cosmology")
        dirpath = utils.rel2realpath(
            "../combined_probes_data/cosmo_grid_sims/fiducial_high_mnu/"
        )

    # Set up the paths needed for the computations
    path_config = utils.rel2realpath(f"../../configs/pipeline_configs/{args.config}")

    path_nz_cmass = utils.rel2realpath(
        "../combined_probes_data/survey_data/data_boss_dr12/nz_cmass_0p4_0p8.txt"
    )

    path_nz_lowz = utils.rel2realpath(
        "../combined_probes_data/survey_data/data_boss_dr12/nz_lowz_0p0_0p4.txt"
    )

    path_nz_kids = utils.rel2realpath(
        "../combined_probes_data/survey_data/data_kids_1000/KiDS1000/SOM_N_of_Z/"
    )

    nz_tomo = {}
    for i in np.arange(1, 6):
        nz_tomo[i] = path_nz_kids + f"/nz_{i}_no_err"

    with open(path_config, mode="r") as f:
        config_loaded = yaml.safe_load(f)
        cosmo_params = (
            config_loaded.get("cosmogrid_fiducial")
            if not high_mnu
            else config_loaded.get("cosmogrid_high_mnu")
        )
        cosmogrid_params = config_loaded.get("cosmogrid_setup")

    lin_bias_cmass = cosmo_params["bc"]
    lin_bias_lowz = cosmo_params["bl"]
    A_IA = cosmo_params["A_IA"]  # leave this as zero for tesing
    boxsize = (
        cosmogrid_params["boxsize"] / 1000.0 / (cosmo_params["h"])
    )  # cosmogrid boxsize in Mpc/h
    n_particles = cosmogrid_params["n_particles"]
    O_NU = cosmo_params["O_nu"]

    eV = astropy.units.eV
    cosmo = FlatLambdaCDM(
        H0=cosmo_params["h"] * 100.0,
        Om0=cosmo_params["Om"] - O_NU,
        Neff=cosmo_params["Neff"],
        Ob0=cosmo_params["Ob"],
        m_nu=cosmo_params["m_nu"] * eV,
        Tcmb0=cosmo_params["TCMB"],
    )

    # set up logger and print args
    logger.set_logger_level(LOGGER, str(args.verbosity))

    LOGGER.debug(
        "######################## Read in command "
        "line arguments as ############################"
    )
    LOGGER.debug(args)
    LOGGER.debug("####################################################")

    return (
        dirpath,
        path_nz_lowz,
        path_nz_cmass,
        nz_tomo,
        lin_bias_lowz,
        lin_bias_cmass,
        A_IA,
        nside,
        boxsize,
        cosmo,
        n_particles,
        out_dir,
        map_type,
    )


def main(indices, args):
    (
        dirpath,
        path_nz_lowz,
        path_nz_cmass,
        nz_tomo,
        lin_bias_lowz,
        lin_bias_cmass,
        A_IA,
        nside,
        boxsize,
        cosmo,
        n_particles,
        out_dir,
        map_type,
    ) = setup(args)

    def compute_maps(map_type=map_type):
        local_scratch = os.environ["TMPDIR"]

        path2zipfile = dirpath + f"/run_{index}/compressed_shells.npz"
        with zipfile.ZipFile(path2zipfile, "r") as zip_ref:
            zip_ref.extractall(local_scratch + "/")

        run_index = str(index)

        directory = local_scratch

        # extract redshifts from file
        info = np.load(directory + "/shell_info.npy")
        z_low = np.array([row[2] for row in info])
        z_high = np.array([row[3] for row in info])

        # load in maps
        maps = np.load(directory + "/shells.npy", mmap_mode="r")

        # Set up construct class with information about simualtions and directory where lightcones stored
        construct_class = construct_maps.construct_map_cosmogrid(
            maps,
            z_low=z_low,
            z_high=z_high,
            nside=nside,
            boxsize=boxsize,
            cosmo=cosmo,
            n_particles=n_particles,
            zi=0,
            zf=3.5,
        )

        if "delta" in map_type:
            LOGGER.info("Computing delta maps")
            lowz_map = construct_class.construct_delta_map(path_nz_lowz, lin_bias_lowz)
            LOGGER.info("done with lowz map moving onto cmass")

            cmass_map = construct_class.construct_delta_map(
                path_nz_cmass, lin_bias_cmass
            )
            LOGGER.info("done with cmass map moving onto cmb Kappa")
            np.save(out_dir + "/delta_map_lowz_run_" + run_index, lowz_map)
            np.save(out_dir + "/delta_map_cmass_run_" + run_index, cmass_map)

        if "kappa_cmb" in map_type:
            LOGGER.info("Computing CMB kappa map")
            kappa_cmb_map = construct_class.construct_kappa_cmb_map()
            LOGGER.info("done with cmb kappa map moving onto isw")
            np.save(out_dir + "/kappa_cmb_map_run_" + run_index, kappa_cmb_map)

        if "isw" in map_type:
            LOGGER.info("Computing ISW map")
            isw_map = construct_class.construct_isw_map(
                temp_path=local_scratch + "/", alpha=None, zmax_for_box=1.2
            )

            LOGGER.info("done with isw map moving onto kappa shear")
            np.save(out_dir + "/isw_map_run_" + run_index, isw_map)

        if "kappa_shear" in map_type:
            LOGGER.info("Computing kappa shear maps")
            kappa_shear_maps = {}
            for i in range(1, 6):
                kappa_shear_maps[i] = construct_class.construct_kappa_map(
                    nz_tomo[i], IA=A_IA
                )
                if i < 5:
                    LOGGER.info(
                        f"done with kappa shear bin_{i} map moving onto next bin"
                    )

                else:
                    LOGGER.info("done with kappa shear bin_5 map")

            for i in range(1, 6):
                np.save(
                    out_dir + f"/kappa_shear_map_bin_{i}_run_" + run_index,
                    kappa_shear_maps[i],
                )

    for index in indices:
        compute_maps()
        yield index
