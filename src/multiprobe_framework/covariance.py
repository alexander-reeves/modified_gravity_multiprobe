from multiprobe_framework import process_data, theory_code, utils

import healpy as hp
import numpy as np
from tqdm import tqdm

import logging
import re

try:
    import pymaster as nmt
except ImportError:
    print("pymaster not found... continuing without it")

# Get the logger
LOGGER = logging.getLogger(__name__)


def create_nmt_fields(
    specind_1,
    specind_2,
    mask_1,
    mask_2,
    beam,
    w_beam_I=None,
    lmax=None,
    maps=[None, None],
):
    """
    A function to create the NaMaster fields for a given pair of spectra. This
    function will create the fields for the given pair of spectra and return
    them to be used in the covariance calculation.

    :param specind_1: the first spectrum index to be used in the covariance matrix
    :param specind_2: the second spectrum index to be used in the covariance matrix
    :param mask_1: the mask for the first spectrum index
    :param mask_2: the mask for the second spectrum index
    :param beam: the beam for the spectra (usually just the pixel window function)
    :param w_beam_I: the beam for the Tempature field if specified
    :param lmax: maximum multipole for the NMT field object. None (or any
        value <= 0) uses the NaMaster default, 3*nside-1.

    :return: f1, f2: the NaMaster fields for the given pair of spectra
    """

    utils.check_specind_exists(specind_1)
    utils.check_specind_exists(specind_2)

    LOGGER.info(f"Beam for the fields: {beam}")

    # NaMaster >= 2 expects lmax=None for its default; -1 would be used literally
    if lmax is not None and lmax <= 0:
        lmax = None

    if lmax is not None:
        beam[0] = beam[0][: lmax + 1]
        beam[2] = beam[2][: lmax + 1]

    if specind_1 not in ["g1", "g2", "g3", "g4", "g5"] and specind_2 not in [
        "g1",
        "g2",
        "g3",
        "g4",
        "g5",
    ]:
        if (specind_1 == "t") & (maps[0] is None):
            w_beam_shape = w_beam_I.shape[0]
            pixel_beam_shape = len(beam[0])

            # pad the beam with zeros to the correct shape
            if w_beam_shape < pixel_beam_shape:
                w_beam_I = np.pad(
                    w_beam_I, (0, len(beam[0]) - w_beam_shape), "constant"
                )
                beam_1 = beam[0] * w_beam_I if w_beam_I is not None else beam[0]

            else:
                beam_1 = beam[0] * w_beam_I[:pixel_beam_shape]

            # ensure the beam is the correct siz
            if lmax is not None:
                beam_1 = beam_1[: lmax + 1]
            f1 = nmt.NmtField(mask_1, maps=maps[0], spin=0, beam=beam_1, lmax=lmax)
        else:
            f1 = nmt.NmtField(mask_1, maps=maps[0], spin=0, beam=beam[0], lmax=lmax)

        if (specind_2 == "t") & (maps[0] is None):
            w_beam_shape = w_beam_I.shape[0]
            pixel_beam_shape = len(beam[0])
            # pad the beam with zeros to the correct shape
            if w_beam_shape < pixel_beam_shape:
                w_beam_I = np.pad(
                    w_beam_I, (0, len(beam[0]) - w_beam_shape), "constant"
                )
                beam_2 = beam[0] * w_beam_I if w_beam_I is not None else beam[0]
            else:
                beam_2 = beam[0] * w_beam_I[:pixel_beam_shape]

            if lmax is not None:
                beam_2 = beam_2[: lmax + 1]
            f2 = nmt.NmtField(mask_2, maps=maps[1], spin=0, beam=beam_2, lmax=lmax)
        else:
            f2 = nmt.NmtField(mask_2, maps=maps[1], spin=0, beam=beam[0], lmax=lmax)

    elif specind_1 in ["g1", "g2", "g3", "g4", "g5"] and specind_2 in [
        "g1",
        "g2",
        "g3",
        "g4",
        "g5",
    ]:
        f1 = nmt.NmtField(mask_1, maps=maps[0], spin=2, beam=beam[2], lmax=lmax)
        f2 = nmt.NmtField(mask_2, maps=maps[1], spin=2, beam=beam[2], lmax=lmax)

    elif specind_2 in ["g1", "g2", "g3", "g4", "g5"]:  # finally the mixed case
        if (specind_1 == "t") & (maps[0] is None):
            w_beam_shape = w_beam_I.shape[0]
            # pad the beam with zeros to the correct shape
            w_beam_I = np.pad(w_beam_I, (0, len(beam[0]) - w_beam_shape), "constant")
            beam_1 = beam[0] * w_beam_I if w_beam_I is not None else beam[0]
            if lmax is not None:
                beam_1 = beam_1[: lmax + 1]
            f1 = nmt.NmtField(mask_1, maps=maps[0], spin=0, beam=beam_1, lmax=lmax)
        else:
            f1 = nmt.NmtField(mask_1, maps=maps[0], spin=0, beam=beam[0], lmax=lmax)

        f2 = nmt.NmtField(mask_2, maps=maps[1], spin=2, beam=beam[2], lmax=lmax)

    else:
        raise ValueError("Invalid spectral index")

    return f1, f2


def return_bpws_covweight(ells, ellmin, ellmax, n_bin, method="log", bin_edges=None):
    """
    A function to return a set of NaMaster bandpowers with logarithmic spacing
    for a given range of ells. Again care required for not having too many lowl
    bins! Here we additionally weight by 2l+1 to provide a cosmic variance
    weighted estimate

    :param ells: the ells to be binned (should start at lmin and go to lmax)
    :param n_bin: the number of bins desired
    :param linear:
        do you actually want linear binning instead of default log bins?
        NB: This uses an old scheme which needs updating:
        be careful about which ells exactly are being included in these bins!

    Note the current function is set-up for tht the ellmin is included in the
    first bin but ellmax is outside of the last bin!

    :return: A set of bandpowers for use in PyMaster and associated weights
    """

    if bin_edges is not None:
        LOGGER.info("using user-supplied bin_edges!")
        bpws = np.full(len(ells), fill_value=-1, dtype=int)

        weights = 2 * ells + 1
        # assume uniform weights
        for i in range(n_bin):
            M = np.logical_and(bin_edges[i] <= ells, ells < bin_edges[i + 1])
            bpws[M] = i

    else:
        if method == "log":
            # Logarithmic bins and avoid rounding error by rounding explicitly.
            # The -.001 offset ensures that the first ell will be included
            # in the fist bin.
            print("ellmin", ellmin)
            print("ellmax", ellmax)

            log_bins = np.geomspace(ellmin - 0.001, ellmax, n_bin + 1, endpoint=True)
            print("log bins", log_bins)

            bpws = np.full(len(ells), fill_value=-1, dtype=int)

            weights = 2 * ells + 1  # weight by the number of independent m-modes
            # assume uniform weights

            ellmin = np.amin(ells)
            for i in range(n_bin):
                M = np.logical_and(log_bins[i] <= ells, ells < log_bins[i + 1])
                bpws[M] = i

        elif method == "linear":
            lin_bins = np.linspace(ellmin - 0.001, ellmax, num=n_bin + 1)

            bpws = np.full(len(ells), fill_value=-1, dtype=int)

            weights = 2 * ells + 1
            # assume uniform weights
            for i in range(n_bin):
                M = np.logical_and(lin_bins[i] <= ells, ells < lin_bins[i + 1])
                bpws[M] = i

        else:
            raise ValueError("method must be either log or linear")

    return bpws, weights


def compute_covariance_term(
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
    path_desi=None,
):
    """
    A function to compute the covariance term for a given pair of spectra.

    This is a wrapper around the NaMaster gaussian_covariance function which
    computes the covariance matrix for a given set of bandpowers.

    :param specind_1: the first spectrum to be used in the covariance matrix
    :param specind_2: the second spectrum to be used in the covariance matrix
    :param theta_nmt: the cosmological parameters to be used in the computation
    :param lmax_noise: the maximum ell to be used in the noise power spectrum
    :param lmax_cw: the maximum ell to be used in the coupling coefficients
    :param cw: the coupling coefficients workspace
    :param w: the workspace for the mask
    :param setup_dict: the dictionary containing the setup information for the spectra
    :param pymaster_workspace_path: the path to the PyMaster workspace
    :param noise_dict: the dictionary containing the noise power spectra
    """

    # get the spin
    if specind_1 not in ["g1", "g2", "g3", "g4", "g5"] and specind_2 not in [
        "g1",
        "g2",
        "g3",
        "g4",
        "g5",
    ]:
        spin = [0, 0]
    elif specind_1 in ["g1", "g2", "g3", "g4", "g5"] and specind_2 in [
        "g1",
        "g2",
        "g3",
        "g4",
        "g5",
    ]:
        spin = [2, 2]
    else:
        spin = [0, 2]

    numb = re.findall(r"\d+", spec)

    if specind_1 == specind_2:  # Auto correlation
        if specind_1[0] != "g":
            spectra_cov = [f"{spec}"]

        else:
            spectra_cov = [f"gg_{numb[0][0]}{numb[0][0]}"]

        classy_theory_nmt_dict, cl_full_dict = theory_code.get_theory_cls(
            theta_dict,
            spectra=spectra_cov,
            path2wsp=pymaster_workspace_path,
            path_desi=path_desi,
            # ellmax=lmax_noise,
        )

        # Add the correct noise terms
        cl_00 = (
            cl_full_dict[f"{spec}"][0:lmax_noise] + noise_dict[specind_1][0:lmax_noise]
        )

        if spin[0] == 0:
            # 0x0 auto correlation case
            covar_term = nmt.gaussian_covariance(
                cw,
                spin[0],
                spin[0],
                spin[0],
                spin[0],
                [cl_00[0 : lmax_cw + 1]],  # TT
                [cl_00[0 : lmax_cw + 1]],
                [cl_00[0 : lmax_cw + 1]],
                [cl_00[0 : lmax_cw + 1]],
                w,
                wb=w,
            )

        else:
            # 2x2 auto correlation case
            cl_bb = 0 * cl_00
            cl_eb = 0 * cl_00
            covar_term = nmt.gaussian_covariance(
                cw,
                spin[0],
                spin[0],
                spin[0],
                spin[0],  # Spins of the 4 fields
                [
                    cl_00[0 : lmax_cw + 1],
                    cl_eb[0 : lmax_cw + 1],
                    cl_eb[0 : lmax_cw + 1],
                    cl_bb[0 : lmax_cw + 1],
                ],  # TT
                [
                    cl_00[0 : lmax_cw + 1],
                    cl_eb[0 : lmax_cw + 1],
                    cl_eb[0 : lmax_cw + 1],
                    cl_bb[0 : lmax_cw + 1],
                ],
                [
                    cl_00[0 : lmax_cw + 1],
                    cl_eb[0 : lmax_cw + 1],
                    cl_eb[0 : lmax_cw + 1],
                    cl_bb[0 : lmax_cw + 1],
                ],
                [
                    cl_00[0 : lmax_cw + 1],
                    cl_eb[0 : lmax_cw + 1],
                    cl_eb[0 : lmax_cw + 1],
                    cl_bb[0 : lmax_cw + 1],
                ],
                w,
                wb=w,
            ).reshape([setup_dict[f"{spec}_n_bin"], 4, setup_dict[f"{spec}_n_bin"], 4])
            covar_term = covar_term[
                :, 0, :, 0
            ]  # select the correct part of the covariance matrix

    else:  # cross-correlation so we need more terms
        spectra_cov = [spec]
        # Now add the required auto_correlations

        if specind_1[0] not in ["g", "d"]:
            spectra_cov += [f"{specind_1}{specind_1}"]
        else:
            spectra_cov += [f"{specind_1[0]}{specind_1[0]}_{numb[0][0]}{numb[0][0]}"]

        if specind_2[0] not in ["g", "d"]:
            spectra_cov += [f"{specind_2}{specind_2}"]

        else:
            if specind_1[0] not in ["g", "d"]:
                spectra_cov += [
                    f"{specind_2[0]}{specind_2[0]}_{numb[0][0]}{numb[0][0]}"
                ]

            else:  # gg-gg xcorr
                spectra_cov += [
                    f"{specind_1[0]}{specind_1[0]}_{numb[0][1]}{numb[0][1]}"
                ]

        # Firstly compute a theoretical Cl
        classy_theory_nmt_dict, cl_full_dict = theory_code.get_theory_cls(
            theta_dict,
            spectra=spectra_cov,
            path2wsp=pymaster_workspace_path,
            path_desi=path_desi,
        )

        cl_dict = {}
        for i, spec_cov in enumerate(spectra_cov):
            cl_spec = cl_full_dict[f"{spec_cov}"][0:lmax_noise]

            if spec_cov == "tt":
                cl_spec = cl_spec 

            if i == 0:
                cl_dict[i] = cl_spec[0:lmax_noise]

            elif i == 1:
                cl_dict[i] = cl_spec[0:lmax_noise] + noise_dict[specind_1][0:lmax_noise]

            elif i == 2:
                cl_dict[i] = cl_spec[0:lmax_noise] + noise_dict[specind_2][0:lmax_noise]

        if spin[1] == 0:
            # 0X0 case
            covar_term = nmt.gaussian_covariance(
                cw,
                spin[0],
                spin[0],
                spin[1],
                spin[1],  # Spins of the 4 fields
                [cl_dict[1][0 : lmax_cw + 1]],
                [cl_dict[0][0 : lmax_cw + 1]],
                [cl_dict[0][0 : lmax_cw + 1]],
                [cl_dict[2][0 : lmax_cw + 1]],
                w,
                wb=w,
            )

        else:
            if spin[0] == spin[1]:
                # 2X2 case
                cl_eb = 0 * cl_dict[0]
                cl_bb = 0 * cl_dict[0]
                covar_term = nmt.gaussian_covariance(
                    cw,
                    spin[0],
                    spin[1],
                    spin[0],
                    spin[1],  # Spins of the 4 fields
                    [
                        cl_dict[1][0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_bb[0 : lmax_cw + 1],
                    ],
                    [
                        cl_dict[0][0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_bb[0 : lmax_cw + 1],
                    ],
                    [
                        cl_dict[0][0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_bb[0 : lmax_cw + 1],
                    ],
                    [
                        cl_dict[2][0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_bb[0 : lmax_cw + 1],
                    ],
                    w,
                    wb=w,
                ).reshape(
                    [setup_dict[f"{spec}_n_bin"], 4, setup_dict[f"{spec}_n_bin"], 4]
                )

                covar_term = covar_term[
                    :, 0, :, 0
                ]  # select the correct part of the covariance matrix

            else:
                # 0X2 case
                cl_tb = 0 * cl_dict[0]
                cl_eb = 0 * cl_dict[0]
                cl_bb = 0 * cl_dict[0]
                covar_term = nmt.gaussian_covariance(
                    cw,
                    spin[0],
                    spin[1],
                    spin[0],
                    spin[1],  # Spins of the 4 fields
                    [cl_dict[1][0 : lmax_cw + 1]],
                    [cl_dict[0][0 : lmax_cw + 1], cl_tb[0 : lmax_cw + 1]],
                    [cl_dict[0][0 : lmax_cw + 1], cl_tb[0 : lmax_cw + 1]],
                    [
                        cl_dict[2][0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_eb[0 : lmax_cw + 1],
                        cl_bb[0 : lmax_cw + 1],
                    ],
                    w,
                    wb=w,
                ).reshape(
                    [setup_dict[f"{spec}_n_bin"], 2, setup_dict[f"{spec}_n_bin"], 2]
                )

                covar_term = covar_term[
                    :, 0, :, 0
                ]  # select the correct part of the covariance matrix

    return covar_term


def kappa_to_gamma(kappa_map, lmax=None):
    """
    Transform a kappa map to a gamma map.

    This is done following the Kaiser-Squires procedure nicely explained in
    https://arxiv.org/abs/1703.09233.

    :param kappa_map: the input kappa map
    :param lmax: the maximum ell to be used in the transformation

    :return: the gamma maps
    """

    nside = hp.npix2nside(kappa_map.size)

    if lmax is None:
        lmax = 3 * nside - 1

    # kappa_alm = hp.map2alm(kappa_map, lmax=lmax)
    kappa_alm = hp.map2alm(kappa_map)
    ell = hp.Alm.getlm(lmax)[0]

    # Add the appropriate factor to the kappa_alm
    fac = np.where(
        np.logical_and(ell != 1, ell != 0),
        np.sqrt(((ell + 2.0) * (ell - 1)) / ((ell + 1) * ell)),
        0,
    )
    kappa_alm *= fac
    t, q, u = hp.alm2map(
        [np.zeros_like(kappa_alm), kappa_alm, np.zeros_like(kappa_alm)], nside=nside
    )
    LOGGER.info(f"are there any nans in the gamma maps? {np.isnan(q).any()}")
    return q, u


def potential_to_kappa(potential_map, lmax=None):
    nside = hp.npix2nside(potential_map.size)

    if lmax is None:
        lmax = 3 * nside - 1

    potential_alm = hp.map2alm(potential_map, lmax=lmax)
    ell = hp.Alm.getlm(lmax)[0]

    # Add the appropriate factor to the potential_alm
    fac = np.where(np.logical_and(ell != 1, ell != 0), (1 / 2) * ell * (ell + 1), 0)

    potential_alm *= fac
    m_k = hp.alm2map(potential_alm, nside=nside)

    return m_k


def load_ufalcon_maps(
    spectra,
    path_maps,
    mask_paths_dict,
    index,
    path_boss,
    path_kids,
    path_cmb,
    path_act,
    noise,
    masked,
    nside,
    noise_alone,
    scale,
    class_reduced_cls,
    modulo_200_index,
    run_no,
    nbar_g_dict=None,
    path_maps_desi=None,
    use_grf=False,
):
    """
    A function to load the UFALCON maps and masks for a given set of spectra.

    This function will load the maps and if desired the masks and noise
    realizations for a given set of spectra. It will return two dictionaries
    containing the maps and masks for each spectrum.
    """
    masks_dict = {}
    maps_dict = {}

    (
        t_loaded,
        kappa_loaded,
        l_loaded,
        c_loaded,
        g1_loaded,
        g2_loaded,
        g3_loaded,
        g4_loaded,
        g5_loaded,
        d1_loaded,
        d2_loaded,
        d3_loaded,
        d4_loaded,
        ka_loaded,  # New flag for ACT DR6 lensing
    ) = (
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,  # Initialize ACT DR6 lensing flag
    )

    for spec in tqdm(spectra):
        LOGGER.info(f"Loading maps for spectrum: {spec}")
        if "t" in spec:
            if not t_loaded:
                m_t = np.load(
                    path_maps + "/isw_map_run_" + str(modulo_200_index) + ".npy"
                )

                if masked:
                    mask_t = np.load(mask_paths_dict["t"])
                    masks_dict["t"] = mask_t

                if noise:
                    cmb_noise_num = str(index % 1000).zfill(3)
                    # cmb_noise_num = str(index % 300).zfill(3)
                    if nside == 2048:
                        extra_string = "005"
                    elif nside == 1024:
                        extra_string = "010"
                    noise_map = hp.fitsfunc.read_map(
                        str(path_cmb)
                        + f"/ffp10_compsep_mc_{nside}/"
                        + f"dx12_v3_commander_cmb_mc_00{cmb_noise_num}_"
                        + f"{extra_string}a_{nside}.fits"
                    )
                    # Follow approach of Ferraro et al.
                    # -> This should be noise dominated anyway!
                    # So neglect ISW component.
                    m_t = noise_map

                    if noise_alone:
                        m_t = noise_map

                # remove monopole
                m_t -= np.mean(m_t)
                maps_dict["t"] = [m_t]
                t_loaded = True

        if "k" in spec:
            if not kappa_loaded:
                m_k = np.load(
                    str(path_maps)
                    + "/kappa_cmb_map_run_"
                    + str(modulo_200_index)
                    + ".npy"
                )

                # Add the class reduced cls to the kappa map to supplement for
                # the missing redshift
                cl_PP_class_reduced = class_reduced_cls["pp"]
                # set random seed
                np.random.seed(index)
                m_p_class = hp.synfast(cl_PP_class_reduced, nside=nside)
                m_k_class = potential_to_kappa(m_p_class)
                m_k += m_k_class

                if masked:
                    mask_k = np.load(mask_paths_dict["k"])
                    masks_dict["k"] = mask_k

                if noise:
                    noise_real = str(index % 300).zfill(3)
                    mf_klm = hp.fitsfunc.read_alm(
                        path_cmb + "/lensing_MV_data/MV/mf_klm.fits"
                    )
                    sim_klm = hp.read_alm(
                        path_cmb + f"/lensing_MV_sim/sim_klm_{noise_real}.fits"
                    )
                    sky_klm = hp.read_alm(
                        path_cmb + f"/lensing_MV_sim_inputs/sky_klm_{noise_real}.fits"
                    )
                    # Subtract input kappa and mean field kappa to get just
                    # the noise term.
                    klm_noise = sim_klm - sky_klm - mf_klm
                    map_noise = hp.alm2map(klm_noise, nside=nside)
                    m_k += map_noise

                    if noise_alone:
                        m_k = map_noise

                # remove monopole
                m_k -= np.mean(m_k)
                maps_dict["k"] = [m_k]
                kappa_loaded = True

        if "l" in spec:
            if not l_loaded:
                m_l = np.load(
                    path_maps + "/delta_map_lowz_run_" + str(modulo_200_index) + ".npy"
                )

                if masked:
                    mask_l = np.load(mask_paths_dict["l"])
                    masks_dict["l"] = mask_l

                if noise:
                    binary_mask_lowz = np.load(mask_paths_dict["l"])
                    ra_lowz, dec_lowz, z_lowz, w_lowz = process_data.get_data_boss(
                        str(path_boss), "lowz"
                    )
                    m_l_poisson = process_data.generate_boss_map(
                        ra_lowz,
                        dec_lowz,
                        w_lowz,
                        binary_mask_lowz,
                        nside,
                        seed_no=int(run_no),
                        mode="random",
                    )
                    m_l += m_l_poisson

                    if noise_alone:
                        m_l = m_l_poisson

                # remove the monopole
                m_l -= np.mean(m_l)
                maps_dict["l"] = [m_l]
                l_loaded = True

        if "c" in spec:
            if not c_loaded:
                m_c = np.load(
                    path_maps + "/delta_map_cmass_run_" + str(modulo_200_index) + ".npy"
                )

                if masked:
                    mask_c = np.load(mask_paths_dict["c"])
                    masks_dict["c"] = mask_c

                if noise:
                    binary_mask_cmass = np.load(mask_paths_dict["c"])
                    ra_cmass, dec_cmass, z_cmass, w_cmass = process_data.get_data_boss(
                        path_boss, "cmass"
                    )
                    m_c_poisson = process_data.generate_boss_map(
                        ra_cmass,
                        dec_cmass,
                        w_cmass,
                        binary_mask_cmass,
                        nside,
                        seed_no=int(run_no),
                        mode="random",
                    )
                    m_c += m_c_poisson

                    if noise_alone:
                        m_c = m_c_poisson

                # remove the monopole
                m_c -= np.mean(m_c)
                maps_dict["c"] = [m_c]
                c_loaded = True

        if spec in np.array(
            [
                "gg_11",
                "gg_12",
                "gg_13",
                "gg_14",
                "gg_15",
                "tg_1",
                "kg_1",
                "cg_1",
                "lg_1",
                "kag_1",
            ]
        ):
            if not g1_loaded:
                kappa_shear_bin = np.load(
                    path_maps
                    + "/kappa_shear_map_bin_1_run_"
                    + str(modulo_200_index)
                    + ".npy"
                )
                m_g_0_bin1, m_g_1_bin1 = kappa_to_gamma(kappa_shear_bin)

                if masked:
                    # load weights for KiDS mask
                    mask_g1 = np.load(mask_paths_dict["g1"])
                    masks_dict["g1"] = mask_g1

                if noise:
                    # Load the noise for the first tomographic bin.
                    e1, e2, w, m_bias, idx = process_data.get_data_kids(
                        path_kids, tomo_bin=1, nside=nside
                    )
                    gamma_0_noise, gamma_1_noise, _ = process_data.generate_kids_map(
                        nside,
                        e1,
                        e2,
                        w,
                        idx,
                        rotate=True,
                        m=m_bias,
                        seed_no=int(run_no) + 1,
                    )
                    m_g_0_bin1 += gamma_0_noise
                    m_g_1_bin1 += gamma_1_noise

                    if noise_alone:
                        m_g_0_bin1 = gamma_0_noise
                        m_g_1_bin1 = gamma_1_noise

                # remove the monopole
                m_g_0_bin1 -= np.mean(m_g_0_bin1)
                m_g_1_bin1 -= np.mean(m_g_1_bin1)
                maps_dict["g1"] = [m_g_0_bin1, m_g_1_bin1]
                g1_loaded = True

        if spec in np.array(
            [
                "gg_12",
                "gg_22",
                "gg_23",
                "gg_24",
                "gg_25",
                "tg_2",
                "kg_2",
                "cg_2",
                "lg_2",
                "kag_2",
            ]
        ):
            if g2_loaded:
                pass

            else:
                kappa_shear_bin = np.load(
                    str(path_maps)
                    + "/kappa_shear_map_bin_2_run_"
                    + str(modulo_200_index)
                    + ".npy"
                )
                m_g_0_bin2, m_g_1_bin2 = kappa_to_gamma(kappa_shear_bin)

                if masked:
                    # load weights for KiDS mask
                    mask_g2 = np.load(mask_paths_dict["g2"])
                    masks_dict["g2"] = mask_g2

                if noise:
                    e1, e2, w, m_bias, idx = process_data.get_data_kids(
                        path_kids, tomo_bin=2, nside=nside
                    )
                    gamma_0_noise, gamma_1_noise, _ = process_data.generate_kids_map(
                        nside,
                        e1,
                        e2,
                        w,
                        idx,
                        rotate=True,
                        m=m_bias,
                        seed_no=int(run_no) + 1,
                    )
                    m_g_0_bin2 += gamma_0_noise
                    m_g_1_bin2 += gamma_1_noise

                    if noise_alone:
                        m_g_0_bin2 = gamma_0_noise
                        m_g_1_bin2 = gamma_1_noise

                # remove the monopole
                m_g_0_bin2 -= np.mean(m_g_0_bin2)
                m_g_1_bin2 -= np.mean(m_g_1_bin2)
                maps_dict["g2"] = [m_g_0_bin2, m_g_1_bin2]
                g2_loaded = True

        if spec in np.array(
            [
                "gg_13",
                "gg_23",
                "gg_33",
                "gg_34",
                "gg_35",
                "tg_3",
                "kg_3",
                "cg_3",
                "lg_3",
                "kag_3",
            ]
        ):
            if g3_loaded:
                pass

            else:
                kappa_shear_bin = np.load(
                    str(path_maps)
                    + "/kappa_shear_map_bin_3_run_"
                    + str(modulo_200_index)
                    + ".npy"
                )
                m_g_0_bin3, m_g_1_bin3 = kappa_to_gamma(kappa_shear_bin)

                if masked:
                    # load weights for KiDS mask
                    mask_g3 = np.load(mask_paths_dict["g3"])
                    masks_dict["g3"] = mask_g3

                if noise:
                    e1, e2, w, m_bias, idx = process_data.get_data_kids(
                        path_kids, tomo_bin=3, nside=nside
                    )
                    gamma_0_noise, gamma_1_noise, _ = process_data.generate_kids_map(
                        nside,
                        e1,
                        e2,
                        w,
                        idx,
                        rotate=True,
                        m=m_bias,
                        seed_no=int(run_no) + 1,
                    )
                    m_g_0_bin3 += gamma_0_noise
                    m_g_1_bin3 += gamma_1_noise

                    if noise_alone:
                        m_g_0_bin3 = gamma_0_noise
                        m_g_1_bin3 = gamma_1_noise

                # remove the monopole
                m_g_0_bin3 -= np.mean(m_g_0_bin3)
                m_g_1_bin3 -= np.mean(m_g_1_bin3)
                maps_dict["g3"] = [m_g_0_bin3, m_g_1_bin3]
                g3_loaded = True

        if spec in np.array(
            [
                "gg_14",
                "gg_24",
                "gg_34",
                "gg_44",
                "gg_45",
                "tg_4",
                "kg_4",
                "cg_4",
                "lg_4",
                "kag_4",
            ]
        ):
            if g4_loaded:
                pass

            else:
                kappa_shear_bin = np.load(
                    str(path_maps)
                    + "/kappa_shear_map_bin_4_run_"
                    + str(modulo_200_index)
                    + ".npy"
                )
                m_g_0_bin4, m_g_1_bin4 = kappa_to_gamma(kappa_shear_bin)

                if masked:
                    mask_g4 = np.load(mask_paths_dict["g4"])
                    masks_dict["g4"] = mask_g4

                if noise:
                    e1, e2, w, m_bias, idx = process_data.get_data_kids(
                        path_kids, tomo_bin=4, nside=nside
                    )
                    gamma_0_noise, gamma_1_noise, _ = process_data.generate_kids_map(
                        nside,
                        e1,
                        e2,
                        w,
                        idx,
                        rotate=True,
                        m=m_bias,
                        seed_no=int(run_no) + 1,
                    )
                    m_g_0_bin4 += gamma_0_noise
                    m_g_1_bin4 += gamma_1_noise

                    if noise_alone:
                        m_g_0_bin4 = gamma_0_noise
                        m_g_1_bin4 = gamma_1_noise

                # remove the monopole
                m_g_0_bin4 -= np.mean(m_g_0_bin4)
                m_g_1_bin4 -= np.mean(m_g_1_bin4)
                maps_dict["g4"] = [m_g_0_bin4, m_g_1_bin4]
                g4_loaded = True

        if spec in np.array(
            [
                "gg_15",
                "gg_25",
                "gg_35",
                "gg_45",
                "gg_55",
                "tg_5",
                "kg_5",
                "cg_5",
                "lg_5",
                "kag_5",
            ]
        ):
            if g5_loaded:
                pass

            else:
                kappa_shear_bin = np.load(
                    str(path_maps)
                    + "/kappa_shear_map_bin_5_run_"
                    + str(modulo_200_index)
                    + ".npy"
                )
                m_g_0_bin5, m_g_1_bin5 = kappa_to_gamma(kappa_shear_bin)

                if masked:
                    mask_g5 = np.load(mask_paths_dict["g5"])
                    masks_dict["g5"] = mask_g5

                if noise:
                    e1, e2, w, m_bias, idx = process_data.get_data_kids(
                        path_kids, tomo_bin=5, nside=nside
                    )
                    gamma_0_noise, gamma_1_noise, _ = process_data.generate_kids_map(
                        nside,
                        e1,
                        e2,
                        w,
                        idx,
                        rotate=True,
                        m=m_bias,
                        seed_no=int(run_no) + 1,
                    )
                    m_g_0_bin5 += gamma_0_noise
                    m_g_1_bin5 += gamma_1_noise

                    if noise_alone:
                        m_g_0_bin5 = gamma_0_noise
                        m_g_1_bin5 = gamma_1_noise

                # remove the monopole
                m_g_0_bin5 -= np.mean(m_g_0_bin5)
                m_g_1_bin5 -= np.mean(m_g_1_bin5)
                maps_dict["g5"] = [m_g_0_bin5, m_g_1_bin5]
                g5_loaded = True

        # finally load in DESI maps signified by d_1 to d_4

        if spec in np.array(["dd_11", "kd_1"]):
            if not d1_loaded:
                if path_maps_desi is None:
                    if not use_grf:
                        m_d1 = np.load(
                            path_maps
                            + "/delta_desi_map_bin_1_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                    else:
                        m_d1 = np.load(
                            path_maps
                            + "/delta_desi_map_grf_bin_1_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                else:
                    if not use_grf:
                        m_d1 = np.load(
                            path_maps_desi
                            + "/delta_desi_map_bin_1_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                    else:
                        m_d1 = np.load(
                            path_maps_desi
                            + "/delta_desi_map_grf_bin_1_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )

                if masked:
                    mask_d1 = np.load(mask_paths_dict["d1"])
                    masks_dict["d1"] = mask_d1

                if noise:
                    nbar_g_1 = nbar_g_dict["bin_1"]
                    noise_map = poisson_galaxy_counts(
                        mask_d1, nbar_g_1, seed_no=int(run_no) + 1
                    )
                    m_d1 += noise_map

                    if noise_alone:
                        m_d1 = noise_map

                maps_dict["d1"] = [m_d1]
                d1_loaded = True

        if spec in np.array(["dd_22", "kd_2"]):
            if not d2_loaded:
                if path_maps_desi is None:
                    if not use_grf:
                        m_d2 = np.load(
                            path_maps
                            + "/delta_desi_map_bin_2_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                    else:
                        m_d2 = np.load(
                            path_maps
                            + "/delta_desi_map_grf_bin_2_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                else:
                    if not use_grf:
                        m_d2 = np.load(
                            path_maps_desi
                            + "/delta_desi_map_bin_2_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                    else:
                        m_d2 = np.load(
                            path_maps_desi
                            + "/delta_desi_map_grf_bin_2_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )

                if masked:
                    mask_d2 = np.load(mask_paths_dict["d2"])
                    masks_dict["d2"] = mask_d2

                if noise:
                    nbar_g_2 = nbar_g_dict["bin_2"]
                    noise_map = poisson_galaxy_counts(
                        mask_d2, nbar_g_2, seed_no=int(run_no) + 1
                    )
                    m_d2 += noise_map

                    if noise_alone:
                        m_d2 = noise_map

                maps_dict["d2"] = [m_d2]
                d2_loaded = True

        if spec in np.array(["dd_33", "kd_3"]):
            if not d3_loaded:
                if path_maps_desi is None:
                    if not use_grf:
                        m_d3 = np.load(
                            path_maps
                            + "/delta_desi_map_bin_3_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                    else:
                        m_d3 = np.load(
                            path_maps
                            + "/delta_desi_map_grf_bin_3_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                else:
                    if not use_grf:
                        m_d3 = np.load(
                            path_maps_desi
                            + "/delta_desi_map_bin_3_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                    else:
                        m_d3 = np.load(
                            path_maps_desi
                            + "/delta_desi_map_grf_bin_3_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )

                if masked:
                    mask_d3 = np.load(mask_paths_dict["d3"])
                    masks_dict["d3"] = mask_d3

                if noise:
                    nbar_g_3 = nbar_g_dict["bin_3"]
                    noise_map = poisson_galaxy_counts(
                        mask_d3, nbar_g_3, seed_no=int(run_no) + 1
                    )
                    m_d3 += noise_map

                    if noise_alone:
                        m_d3 = noise_map

                maps_dict["d3"] = [m_d3]
                d3_loaded = True

        if spec in np.array(["dd_44", "kd_4"]):
            if not d4_loaded:
                if path_maps_desi is None:
                    if not use_grf:
                        m_d4 = np.load(
                            path_maps
                            + "/delta_desi_map_bin_4_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                    else:
                        m_d4 = np.load(
                            path_maps
                            + "/delta_desi_map_grf_bin_4_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                else:
                    if not use_grf:
                        m_d4 = np.load(
                            path_maps_desi
                            + "/delta_desi_map_bin_4_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )
                    else:
                        m_d4 = np.load(
                            path_maps_desi
                            + "/delta_desi_map_grf_bin_4_run_"
                            + str(modulo_200_index)
                            + ".npy"
                        )

                if masked:
                    mask_d4 = np.load(mask_paths_dict["d4"])
                    masks_dict["d4"] = mask_d4

                if noise:
                    nbar_g_4 = nbar_g_dict["bin_4"]
                    noise_map = poisson_galaxy_counts(
                        mask_d4, nbar_g_4, seed_no=int(run_no) + 1
                    )
                    m_d4 += noise_map

                    if noise_alone:
                        m_d4 = noise_map

                maps_dict["d4"] = [m_d4]
                d4_loaded = True

        if "ka" in spec:
            if not ka_loaded:
                m_ka = np.load(
                    str(path_maps)
                    + "/kappa_cmb_map_run_"
                    + str(modulo_200_index)
                    + ".npy"
                )

                # Add the class reduced cls to the kappa map to supplement for
                # the missing redshift.
                cl_PP_class_reduced = class_reduced_cls["pp"]
                # set random seed
                np.random.seed(index)
                m_p_class = hp.synfast(cl_PP_class_reduced, nside=nside)
                m_k_class = potential_to_kappa(m_p_class)
                m_ka += m_k_class

                if masked:
                    mask_ka = np.load(mask_paths_dict["ka"])
                    masks_dict["ka"] = mask_ka

                if noise:
                    ind = index % 400
                    ind += 1
                    noise_real = str(ind).zfill(
                        4
                    )  # cycle through the 400 ACT simulations
                    sim_klm = hp.read_alm(
                        path_act
                        + "/simulations"
                        + "/kappa_alm_sim_act_dr6_lensing_v1_baseline"
                        + f"_{noise_real}.fits"
                    )
                    sky_klm = hp.read_alm(
                        path_act
                        + f"/sim_inputs/kappa_alm/input_kappa_alm_sim_{noise_real}.fits"
                    ).astype(np.complex128)

                    map_sim = hp.alm2map(sim_klm, nside=nside)
                    map_input = hp.alm2map(sky_klm, nside=nside)
                    # need to rotate into galactic coordinates
                    r = hp.Rotator(coord=["C", "G"])
                    map_noise = (
                        r.rotate_map_alms(map_sim - map_input) * masks_dict["ka"]
                    )
                    m_ka += map_noise

                    if noise_alone:
                        m_ka = map_noise

                maps_dict["ka"] = [m_ka]
                ka_loaded = True

    return maps_dict, masks_dict


def get_nmt_cl(
    spec,
    maps1,
    maps2,
    mask1,
    mask2,
    path_wsp,
    data_dir,
    nside,
    save_coupled=False,
):
    """
    Return the NaMaster computed Cl for a set of maps and masks.

    Maps should be specified at lists, with the spin of the map implicit in the
    number of maps passed in the list.
    """

    beam = {}
    beam[0], beam[2] = hp.pixwin(nside=nside, pol=True)

    spin_1 = utils.get_spin(maps1)
    spin_2 = utils.get_spin(maps2)

    specind_1, specind_2 = utils.get_specinds(spec)

    f_0, f_1 = create_nmt_fields(
        specind_1,
        specind_2,
        mask1,
        mask2,
        beam,
        maps=[maps1, maps2],
        w_beam_I=None,
        lmax=-1,
    )

    # set up the non-deprojection bias steps
    w = nmt.NmtWorkspace()

    w.read_from(path_wsp + f"/pymaster_workspace_{spec}.fits")

    cl_coupled = nmt.compute_coupled_cell(f_0, f_1)

    # Note: save_coupled functionality disabled due to undefined index parameter
    # if save_coupled:
    #     np.save(
    #         data_dir + f"/UFalcon_cls/coupled_cells/cell_spec_{spec}_index_{index}",
    #         cl_coupled,
    #     )

    cl_compute = w.decouple_cell(cl_coupled)

    if (spin_1 == 0) & (spin_2 == 0):
        return cl_compute[0]

    elif (spin_1 == 0) & (spin_2 == 2) or (spin_1 == 2) & (spin_2 == 0):
        return cl_compute[0]

    elif (spin_1 == 2) & (spin_2 == 2):
        cl_compute_ee = cl_compute[0]
        cl_compute_bb = cl_compute[3]
        return cl_compute_ee, cl_compute_bb


def poisson_galaxy_counts(mask, nbar_deg2, nside=2048, seed_no=0):
    """
    Generate a Poisson realization of galaxy counts per HEALPix pixel given a
    mask and mean density.

    Parameters:
    - mask (numpy array): Mask array for HEALPix pixels where galaxies are
      allowed (1 for allowed, 0 for masked).
    - nbar_deg2 (float): Mean galaxy density in deg^-2.
    - nside (int): HEALPix resolution parameter, default is 2048.

    Returns:
    - galaxy_counts (numpy array): Array of Poisson-sampled galaxy counts for
      each pixel, 0 where masked.
    """
    # Calculate pixel area in square degrees for the given nside
    pixel_area_deg2 = hp.nside2pixarea(nside, degrees=True)

    # Mean galaxy count per pixel based on density and pixel area
    mean_galaxy_count_per_pixel = nbar_deg2 * pixel_area_deg2

    # Generate Poisson galaxy counts where mask is 1 (unmasked pixels)
    galaxy_counts = np.zeros_like(mask, dtype=int)
    unmasked_pixels = mask > 0
    np.random.seed(seed_no)
    galaxy_counts[unmasked_pixels] = np.random.poisson(
        mean_galaxy_count_per_pixel, size=np.sum(unmasked_pixels)
    )
    overdensity_map = np.full_like(mask, 0.0, dtype=float)
    overdensity_map[unmasked_pixels] = (
        galaxy_counts[unmasked_pixels] - mean_galaxy_count_per_pixel
    ) / mean_galaxy_count_per_pixel

    return overdensity_map


def compute_ufalcon_cls(
    spec,
    maps_dict,
    masks_dict,
    masked,
    nside,
    pw0,
    pw1,
    data_dir,
    path_wsp,
    class_reduced_cls,
):
    specind_1, specind_2 = utils.get_specinds(spec)

    pw0 = hp.pixwin(nside=nside)
    if masked:
        if spec == "kk":
            # Update May 2023: found the official likelihood binning so will
            # use this to generate our own covmat for the cross-covariance terms
            bin_mat_lens = np.loadtxt(
                data_dir
                + "/survey_data/data_planck_2018/lensing_official_like/"
                + "binning_matrix.txt"
            ).reshape(9, -1)
            ellmin = 8
            # bin_mat_lens = np.loadtxt(
            #     data_dir
            #     + "/survey_data/data_planck_2018/lensing_official_like"
            #     + "/smicadx12_Dec5_ftl_mv2_ndclpp_p_teb_consext8_CMBmarged"
            #     + ".dataset_EXTRACT/binning_plus_correction_matrix.txt"
            # ).reshape(9, -1)
            # Use fsky correction to upweight the kk component following:
            # https://arxiv.org/abs/1807.06210
            ellmin = 2
            fsky = 0.671
            cl_unbinned = hp.anafast(maps_dict["k"].copy() * masks_dict["k"].copy()) / (
                pw0 * pw0 * fsky
            )
            cl_compute = np.dot(
                bin_mat_lens, cl_unbinned[ellmin : bin_mat_lens.shape[1] + ellmin].T
            ).T

        elif spec == "kaka":
            # A second special case where we shave another official binning matrix
            bin_mat_lens = np.loadtxt(
                data_dir
                + "/survey_data/ACT_dr6_lensing/binning_matrix_ACT-DR6_Clkk.txt"
            )
            # Use fsky correction to upweight the kk component following:
            # https://arxiv.org/abs/1807.06210
            fsky = 0.23  # ACT sky area
            ellmin = 0
            cl_unbinned = hp.anafast(
                maps_dict["ka"].copy() * masks_dict["ka"].copy()
            ) / (pw0 * pw0 * fsky)
            cl_compute = np.dot(
                bin_mat_lens, cl_unbinned[ellmin : bin_mat_lens.shape[1] + ellmin].T
            ).T

        # elif spec == "kt":
        #     # A second special case where we supplement the Cl with a missing
        #     # piece from the class reduced Cls
        #     mask_1 = masks_dict[specind_1].copy()
        #     mask_2 = masks_dict[specind_2].copy()
        #     cl_compute = get_nmt_cl(
        #         spec,
        #         maps_dict[specind_1].copy(),
        #         maps_dict[specind_2].copy(),
        #         mask_1,
        #         mask_2,
        #         path_wsp,
        #         data_dir,
        #         nside,
        #     )

        # ells_class_tk = np.arange(class_reduced_cls["tp"].shape[0])
        # cl_tk_class = (
        #     class_reduced_cls["tp"]
        #     * (1.0 / 2.0)
        #     * ells_class_tk
        #     * (ells_class_tk + 1.0)
        # )  # tk class already in unit of K so no temperature correction
        # m_kt_class = hp.synfast(cl_tk_class, nside=nside)
        # cl_kt_class_binned = get_nmt_cl(
        #     spec,
        #     [m_kt_class].copy(),
        #     [m_kt_class].copy(),
        #     masks_dict[specind_1].copy(),
        #     masks_dict[specind_2].copy(),
        #     path_wsp,
        #     data_dir,
        #     nside,
        #     class_reduced_cls,
        # )
        # cl_compute = cl_compute + cl_kt_class_binned

        else:
            mask_1 = masks_dict[specind_1].copy()
            mask_2 = masks_dict[specind_2].copy()
            cl_compute = get_nmt_cl(
                spec,
                maps_dict[specind_1].copy(),
                maps_dict[specind_2].copy(),
                mask_1,
                mask_2,
                path_wsp,
                data_dir,
                nside,
            )

    else:
        # if both spectra have a single map then we can just use anafast
        if len(maps_dict[specind_1]) == 1 and len(maps_dict[specind_2]) == 1:
            cl_compute = hp.anafast(maps_dict[specind_1], maps_dict[specind_2])
            cl_compute /= pw0 * pw0

        else:
            map_1 = maps_dict[specind_1]
            map_2 = maps_dict[specind_2]
            # Handle spectra with two maps using alm decomposition for speed boost
            if len(map_1) == 2:
                alm_e1, alm_b1 = hp.map2alm_spin(map_1, 2)
                pixwin_1 = pw1
            else:
                alm_e1 = hp.map2alm(map_1)
                pixwin_1 = pw0

            if len(map_2) == 2:
                alm_e2, alm_b2 = hp.map2alm_spin(map_2, 2)
                pixwin_2 = pw1
            else:
                alm_e2 = hp.map2alm(map_2)
                pixwin_2 = pw0

            cl_compute = hp.alm2cl(alm_e1, alm_e2) / (pixwin_1 * pixwin_2)

            print(f"spec{spec}", cl_compute)
            # if shear-shear correlation also return the B-modes
            if len(map_1) == 2 and len(map_2) == 2:
                cl_bb = hp.alm2cl(alm_b1, alm_b2) / (pw1 * pw1)
                cl_compute = cl_compute, cl_bb

        if spec == "kt":
            # A special case where we supplement the Cl with a missing piece
            # from the class reduced Cls.
            ells_class_tk = np.arange(class_reduced_cls["tp"].shape[0])
            cl_tk_class = (
                class_reduced_cls["tp"]
                * (1.0 / 2.0)
                * ells_class_tk
                * (ells_class_tk + 1.0)
            )
            m_kt_class = hp.synfast(cl_tk_class, nside=nside)
            cl_kt_class = hp.anafast(m_kt_class)
            cl_compute = cl_compute + cl_kt_class

    return cl_compute
