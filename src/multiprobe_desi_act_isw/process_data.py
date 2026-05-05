from multiprobe_desi_act_isw import utils

import healpy as hp
import numpy as np
from astropy.io import fits

try:
    import pymaster as nmt
except ImportError:
    print("pymaster not found... continuing without it")


def load_isw_data(path_planck, path_masks, nside=2048, scale=1.0):
    print("loading planck 2018 confidence masks.")
    mask_t = np.load(
        path_masks + f"/masks_{nside}/mask_planck_I_nside{nside}_apo_{scale}.npy"
    )

    print("loading full mission beam transfer function")

    with fits.open(path_planck + "/COM_CMB_IQU-commander_2048_R3.00_full.fits") as hdul:
        hdul.info()
        w_beam_I = hdul[2].data["INT_BEAM"][:]
        w_beam_pol = hdul[2].data["POL_BEAM"][:]

    print("loading half-mission maps for noise estimate, keeping 2048 resolution")

    path2hm1 = str(path_planck) + "/COM_CMB_IQU-commander_2048_R3.00_hm1.fits"
    path2hm2 = str(path_planck) + "/COM_CMB_IQU-commander_2048_R3.00_hm2.fits"

    I_hm1, I_hm2 = (
        hp.fitsfunc.read_map(path2hm1, field=0),
        hp.fitsfunc.read_map(path2hm2, field=0),
    )
    I_hmhd, I_hmhs = (I_hm1 - I_hm2) / 2.0, (I_hm1 + I_hm2) / 2.0

    if nside != 2048:
        print("downgrading planck data maps")
        I_hmhd, I_hmhs = (
            hp.pixelfunc.ud_grade(I_hmhd, nside),
            hp.pixelfunc.ud_grade(I_hmhs, nside),
        )

    return I_hmhd, I_hmhs, mask_t, w_beam_I, w_beam_pol


def load_cmb_lensing_data(path_planck, path_masks, nside=2048, scale=1.0):
    mask_k = np.load(
        path_masks + f"/masks_{nside}/mask_planck_lensing_nside{nside}_apo_{scale}.npy"
    )
    print("loading planck 2018 CMB lensing confidence mask.")

    data_klm = hp.fitsfunc.read_alm(path_planck + "/lensing_MV_data/MV/dat_klm.fits")
    kappa_map = hp.sphtfunc.alm2map(data_klm, nside=nside, pixwin=True)

    return kappa_map, data_klm, mask_k


def load_cmb_lensing_data_act(act_path, path_masks, nside=2048, scale=1.0):
    mask_k = np.load(
        path_masks + f"/masks_{nside}/mask_act_dr6_lensing_v1_healpix_nside_{nside}.npy"
    )
    print("loading ACT DR6 lensing mask (apodized as required).")

    data_klm = hp.fitsfunc.read_alm(
        act_path + "/maps/baseline/filtered_alm_ell_leq_3000.fits"
    )
    rot = hp.rotator.Rotator(coord=["C", "G"])
    data_klm = rot.rotate_alm(data_klm)
    kappa_map = hp.sphtfunc.alm2map(data_klm, nside=nside, pixwin=True)

    return kappa_map, data_klm, mask_k


def load_desi_lrgs_data(path_desi, path_masks, tomo_bin, nside=2048):
    mask_desi = np.load(
        path_masks + f"/masks_{nside}/desi_lrg_mask_nside_{nside}_bin{tomo_bin}.npy"
    )
    print("loading DESI LRG mask")
    data_map = np.load(path_desi + f"/maps_nside_2048_bin{tomo_bin}.npy")

    return data_map, mask_desi


def prepare_data(
    spec, path_masks, path_cmb, path_act, path_desi, nside, scale
):
    specind_1, specind_2 = utils.get_specinds(spec)

    maps_dict = {}
    masks_dict = {}
    noise_dict = {}
    beam_dict = {}

    for _, specind in enumerate([specind_1, specind_2]):
        if specind == "t":
            I_hmhd, I_hmhs, mask_t, w_beam_I, w_beam_pol = load_isw_data(
                path_cmb, path_masks, nside=nside, scale=scale
            )
            maps_dict["t"] = [I_hmhs]
            masks_dict["t"] = mask_t
            beam_dict["t"] = w_beam_I
            noise_dict["t"] = None  # only used in cross-correlation

        if specind == "k":
            kappa_map, data_klm, mask_k = load_cmb_lensing_data(
                path_cmb, path_masks, scale=scale
            )
            maps_dict["k"] = [kappa_map]
            masks_dict["k"] = mask_k
            beam_dict["k"] = None
            noise_dict["k"] = None

        if specind == "ka":
            kappa_map, data_klm, mask_k = load_cmb_lensing_data_act(
                path_act, path_masks, scale=scale
            )
            maps_dict["ka"] = [kappa_map]
            masks_dict["ka"] = mask_k
            beam_dict["ka"] = None
            noise_dict["ka"] = None

        if specind.startswith("d"):
            tomo_bin = int(specind[1])
            data_map, mask_desi = load_desi_lrgs_data(
                path_desi, path_masks, tomo_bin, nside=2048
            )
            maps_dict[specind] = [data_map]
            masks_dict[specind] = mask_desi
            desi_poisson_mean = np.load(
                path_desi + f"/cl_poisson_nside_2048_bin{tomo_bin}_alex4.npy"
            )
            noise_dict[specind] = [desi_poisson_mean]
            beam_dict[specind] = None

    return maps_dict, masks_dict, noise_dict, beam_dict


def get_nmt_cl_data(
    spec,
    maps1,
    maps2,
    mask1,
    mask2,
    config_dict,
    path2wsp,
    noise_realization=None,
    instrument_beam=None,
    no_pixwin=False,
    nside=2048,
):
    """
    Return the NaMaster computed Cl for a set of maps and masks.

    Maps should be specified at lists, with the spin of the map implicit in the
    number of maps passed in the list. Noise realization: remove an average
    noise cl from the computed fullsky Cl.
    """

    beam = {}
    beam[0] = hp.pixwin(nside=nside, pol=True)[0]
    beam[2] = hp.pixwin(nside=nside, pol=True)[1]

    if no_pixwin:
        beam[0] = None
        beam[2] = None

    spin_1 = utils.get_spin(maps1)
    spin_2 = utils.get_spin(maps2)

    f_0 = nmt.NmtField(mask1, maps1, beam=beam[spin_1], n_iter=3)
    f_1 = nmt.NmtField(mask2, maps2, beam=beam[spin_2], n_iter=3)

    if instrument_beam is not None:
        if spec[0] == "t":
            ins_beam_shape = len(instrument_beam)
            instrument_beam = np.pad(
                instrument_beam, (0, 3 * nside - ins_beam_shape), "constant"
            )
            beam = (
                beam[spin_1] * instrument_beam
                if beam[spin_1] is not None
                else instrument_beam
            )
            f_0 = nmt.NmtField(mask1, maps1, beam=beam)

        if spec[1] == "t":
            ins_beam_shape = len(instrument_beam)
            instrument_beam = np.pad(
                instrument_beam, (0, 3 * nside - ins_beam_shape), "constant"
            )
            beam = (
                beam[spin_1] * instrument_beam
                if beam[spin_1] is not None
                else instrument_beam
            )
            f_1 = nmt.NmtField(mask2, maps2, beam=beam)

    w = nmt.NmtWorkspace()
    w.read_from(path2wsp + f"/pymaster_workspace_{spec}.fits")

    cl_coupled = nmt.compute_coupled_cell(f_0, f_1)

    if noise_realization is not None:
        cl_compute = w.decouple_cell(cl_coupled, cl_noise=noise_realization)

    else:
        cl_compute = w.decouple_cell(cl_coupled)

    if (spin_1 == 0) & (spin_2 == 0):
        print(cl_compute[0])

        assert cl_compute[0].shape[0] == config_dict[f"{spec}_n_bin"]
        return cl_compute[0]

    elif (spin_1 == 0) & (spin_2 == 2) or (spin_1 == 2) & (spin_2 == 0):
        assert cl_compute[0].shape[0] == config_dict[f"{spec}_n_bin"]

        return cl_compute[0]

    elif (spin_1 == 2) & (spin_2 == 2):
        cl_compute_ee = cl_compute[0]
        cl_compute_bb = cl_compute[3]

        return cl_compute_ee, cl_compute_bb
