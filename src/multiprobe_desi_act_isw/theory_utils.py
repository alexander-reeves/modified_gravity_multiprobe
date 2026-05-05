import numpy as np
from cosmic_toolbox import logger

try:
    import pyccl as ccl
    import pymaster as nmt

    ccl.gsl_params["INTEGRATION_EPSREL"] = 1e-5
    ccl.gsl_params.LENSING_KERNEL_SPLINE_INTEGRATION = True
except ImportError:
    print("pymaster and/or pyccl not found... continuing without it")

from multiprobe_desi_act_isw import utils

LOGGER = logger.get_logger(__name__)


def _pad_nz_for_fkem(z, nz):
    """
    Add z=0, nz=0 at the start of n(z) if not already present.

    This is a workaround for a bug in CCL's FKEM non-Limber integration
    where tracers with der_bessel=-1 (magnification bias, weak lensing,
    CMB lensing) produce incorrect results if the n(z) doesn't start at z=0.

    See: https://github.com/LSSTDESC/CCL/issues/XXXX

    :param z: Redshift array
    :param nz: n(z) array
    :return: Padded (z, nz) arrays
    """
    if z[0] > 0:
        z = np.concatenate([[0.0], z])
        nz = np.concatenate([[0.0], nz])
    return z, nz


def get_lss_spectra(
    cosmo_ccl,
    theta_dict,
    spectra,
    cl_dict,
    ells,
    path_desi,
    l_limber=20,  # Use beyond Limber for ell < l_limber, Limber for ell >= l_limber
):
    """
    Setup the parameters for the CCL calculations.

    Builds CCL tracers for DESI LRG number counts (4 tomo bins), Planck/ACT
    CMB lensing convergence, and Planck ISW temperature. Computes angular Cls
    for the requested cross- and auto-spectra.

    :param theta_dict: Dictionary containing the cosmological + nuisance parameters
    :param path_desi: Path to DESI redshift distributions (nz_{1..4}.txt)
    :param spectra: List of spectra to calculate
    """
    use_beyond_limber = l_limber != -1

    nz_desi_dict = {i: np.loadtxt(f"{path_desi}/nz_{i}.txt") for i in range(1, 5)}
    z_desi = {}
    nz_desi = {}
    for i in range(1, 5):
        z = nz_desi_dict[i][:, 0]
        nz = nz_desi_dict[i][:, 1]
        if use_beyond_limber:
            z, nz = _pad_nz_for_fkem(z, nz)
        z_desi[i] = z
        nz_desi[i] = nz

    # from Table 1. of NS paper
    mag_default_dict = {"d1": 0.972, "d2": 1.044, "d3": 0.974, "d4": 0.988}

    if "mag_bias_d1" in theta_dict:
        mag_dict = {f"d{i}": theta_dict[f"mag_bias_d{i}"] for i in range(1, 5)}
    else:
        mag_dict = {f"d{i}": mag_default_dict[f"d{i}"] for i in range(1, 5)}

    tracer_dict = {
        "d1": ccl.NumberCountsTracer(
            cosmo_ccl,
            has_rsd=True,
            dndz=(z_desi[1], nz_desi[1]),
            bias=(z_desi[1], theta_dict["bias_d1"] * np.ones_like(z_desi[1])),
            mag_bias=(z_desi[1], mag_dict["d1"] * np.ones_like(z_desi[1])),
        ),
        "d2": ccl.NumberCountsTracer(
            cosmo_ccl,
            has_rsd=True,
            dndz=(z_desi[2], nz_desi[2]),
            bias=(z_desi[2], theta_dict["bias_d2"] * np.ones_like(z_desi[2])),
            mag_bias=(z_desi[2], mag_dict["d2"] * np.ones_like(z_desi[2])),
        ),
        "d3": ccl.NumberCountsTracer(
            cosmo_ccl,
            has_rsd=True,
            dndz=(z_desi[3], nz_desi[3]),
            bias=(z_desi[3], theta_dict["bias_d3"] * np.ones_like(z_desi[3])),
            mag_bias=(z_desi[3], mag_dict["d3"] * np.ones_like(z_desi[3])),
        ),
        "d4": ccl.NumberCountsTracer(
            cosmo_ccl,
            has_rsd=True,
            dndz=(z_desi[4], nz_desi[4]),
            bias=(z_desi[4], theta_dict["bias_d4"] * np.ones_like(z_desi[4])),
            mag_bias=(z_desi[4], mag_dict["d4"] * np.ones_like(z_desi[4])),
        ),
        "k": ccl.CMBLensingTracer(
            cosmo_ccl, z_source=1090.0, n_samples=1000
        ),  # increase n_samples to 5X default for good accuracy
        "ka": ccl.CMBLensingTracer(
            cosmo_ccl, z_source=1090.0, n_samples=1000
        ),  # increase n_samples to 5X default for good accuracy
        "t": ccl.ISWTracer(cosmo_ccl, n_chi=4096),
    }

    for spec in spectra:
        if spec not in ["tt", "te", "ee"]:
            specind_1, specind_2 = utils.get_specinds(spec)
            tracer_1 = tracer_dict[specind_1]
            tracer_2 = tracer_dict[specind_2]

            # Check if either tracer is ISW (tracer key 't')
            # For ISW cross-correlations, use standard Limber (higher l_limber value)
            if specind_1 == "t" or specind_2 == "t":
                l_limber_value = (
                    -1
                )  # Use standard Limber for all ell (no beyond-Limber)
            else:
                l_limber_value = l_limber  # Use beyond Limber for ell < l_limber

            cl_dict[spec] = ccl.angular_cl(
                cosmo_ccl,
                tracer_1,
                tracer_2,
                ells,
                l_limber=l_limber_value,
                non_limber_integration_method="FKEM",
                limber_max_error=0.001,  # Tighter tolerance (default 0.01)
                fkem_Nchi=500,  # More chi points for better accuracy (default uses min kernel sampling)
            )

    return cl_dict


def apply_binning(spec, path_to_workspace, cl_dict):
    """
    Reads and processes the spectrum based on the spec identifier.

    :param spec: The spectrum identifier
    :param path_to_workspace: Path to the NaMaster workspace
    :param cl_dict: Dictionary containing the fullsky cls

    :return: cl_realisation: The binned cls
    """
    if spec in ["tt", "ee", "te", "kk", "kaka"]:
        return cl_dict[f"{spec}"]  # Return cl_full only, no binning of cmb cls

    w = nmt.NmtWorkspace()
    w.read_from(f"{path_to_workspace}/pymaster_workspace_{spec}.fits")

    cl_full = cl_dict[spec]

    # Set monopole and dipole to zero for consistency with rest of analysis.
    cl_full[:2] = 0

    coupled = w.couple_cell(np.array([cl_full]))

    cl_realisation = w.decouple_cell(coupled)
    return cl_realisation[0]
