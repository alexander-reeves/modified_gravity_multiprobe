"""
This file outputs a theory computation of masked cls using Class to compute
the non-liner matter power spectrum with a HALOFIT non-linear calculation.

Observable spectra are then computed using the modified 'Obs_classy' file which
uses PyCosmo-like syntax with Classy functions to compute the cls for a range
of different observable spectra. This includes the possibility to 'bin' the
output Cls with a NamAster workspace parameter that is included in the function
(if None means no binning applied and recover exact full-sky Cls).
"""

from multiprobe_desi_act_isw import theory_utils, utils

import numpy as np
from classy import Class
from cosmic_toolbox import logger

try:
    import pyccl as ccl
    from axiclassy import Class as axiClass

    ccl.gsl_params.LENSING_KERNEL_SPLINE_INTEGRATION = False
    # increase accuracy parameter for CCL from classy import Class
except ImportError:
    print("pyccl not found... continuing without it")
    from classy import Class as axiClass


LOGGER = logger.get_logger(__name__)


# ToDo: add Bacco emu functionality for CCL
def get_theory_cls(
    theta_dict,
    spectra,
    path2wsp,
    ellmin=0,
    ellmax=6500,
    binning=True,
    precise=False,
    extra_class_args={},
    path_desi=None,
    return_sigma8=False,
    matter_power_spectrum="halofit",
    verbose=False,
    l_limber=60,
    massless_neutrinos=False,
):
    """
    Compute the theory Cls for the given cosmological parameters.

    :param theta_dict: Dictionary containing the cosmological parameters
    :param spectra: List of spectra to calculate
    :param path2wsp: Path to the NaMaster workspace for binning
    :param ellmin: Minimum ell value
    :param ellmax: Maximum ell value
    :param binning: Whether to apply binning to the Cls
    :param extra_class_args: Extra arguments passed to Class if desired
    :param massless_neutrinos: Whether to use massless neutrinos
    """

    # Define default values for the parameters
    defaults = {
        "omega_b": 0.022,
        "omega_cdm": 0.12,
        "n_s": 0.96,
        "tau_reio": 0.055,
        "m_ncdm": 0.02,
        "A_L": 1.0,
        "bias_d1": 1.8,
        "bias_d2": 2.0,
        "bias_d3": 2.2,
        "bias_d4": 2.4,
        "w0_fld": -1.0,
        "wa_fld": 0.0,
        # "fEDE": 0.0,
        # "thetai_scf": 2.83,
        # "log10z_c": 3.562,
        "fraction_axion_ac": 0.0,
        "log10_axion_ac": -3.56,
        "theta_i": 2.72,
    }


    for param in defaults.keys():
        if param not in theta_dict:
            if verbose:
                LOGGER.warning(
                    f"{param} not found in theta_dict, "
                    f"using default value: {defaults[param]}"
                )
            theta_dict[param] = theta_dict.get(param, defaults[param])

    if "logT_AGN" in theta_dict:
        if verbose:
            LOGGER.info("Using HMcode Baryon feedback model")
        extra_parameters = {
            "camb": {
                "halofit_version": "mead2020_feedback",
                "HMCode_logT_AGN": theta_dict["logT_AGN"],
                "dark_energy_model": "ppf",
            },
        }
    else:
        extra_parameters = None

    cl_dict = {}
    ells = np.arange(ellmin, ellmax)

    class_computed = False
    lss_computed = False

    for spec in spectra:
        if spec in np.array(["tt", "te", "ee"]):
            if not class_computed:
                # precision parameters from https://arxiv.org/abs/2503.14454
                precision_parameters = {
                    "modes": "s",
                    "delta_l_max": 1800,
                    "l_logstep": 1.025,
                    "l_linstep": 20,
                    "perturbations_sampling_stepsize": 0.05,
                    "l_switch_limber": 30.0,
                    "hyper_sampling_flat": 32,
                    "l_max_g": 40,
                    "l_max_ur": 35,
                    "l_max_pol_g": 60,
                    "ur_fluid_approximation": 2,
                    "ur_fluid_trigger_tau_over_tau_k": 130.0,
                    "radiation_streaming_approximation": 2,
                    "radiation_streaming_trigger_tau_over_tau_k": 240.0,
                    "hyper_flat_approximation_nu": 7000.0,
                    "transfer_neglect_delta_k_S_t0": 0.17,
                    "transfer_neglect_delta_k_S_t1": 0.05,
                    "transfer_neglect_delta_k_S_t2": 0.17,
                    "transfer_neglect_delta_k_S_e": 0.17,
                    "accurate_lensing": 1,
                    "start_small_k_at_tau_c_over_tau_h": 0.0004,
                    "start_large_k_at_tau_h_over_tau_k": 0.05,
                    "tight_coupling_trigger_tau_c_over_tau_h": 0.005,
                    "tight_coupling_trigger_tau_c_over_tau_k": 0.008,
                    "start_sources_at_tau_c_over_tau_h": 0.006,
                    "l_max_ncdm": 30,
                    "tol_ncdm_synchronous": 1e-6,
                }

                classy_params = {
                    # "h": theta_dict["h"],
                    "omega_b": theta_dict["omega_b"],
                    "omega_cdm": theta_dict["omega_cdm"],
                    # "sigma8": theta_dict["sigma8"],
                    "n_s": theta_dict["n_s"],
                    "tau_reio": theta_dict["tau_reio"],
                    "m_ncdm": theta_dict["m_ncdm"],
                    "A_L": theta_dict["A_L"],
                    "w0_fld": theta_dict["w0_fld"],
                    "wa_fld": theta_dict["wa_fld"],
                    "Omega_Lambda": 0.0,  # required for DE model
                    "N_ur": 0.00641,
                    "N_ncdm": 1,
                    "deg_ncdm": 3,
                    "lensing": "yes",
                    "output": "tCl,pCl,lCl",
                    "l_max_scalars": ellmax,
                }

                if massless_neutrinos:
                    classy_params['N_ncdm'] = 0
                    classy_params['N_ur'] = 3.046
                    classy_params.pop('deg_ncdm')
                    classy_params.pop('m_ncdm')
                    classy_params['non linear'] = 'hmcode'
                    classy_params['nonlinear_min_k_max'] = 20

                M = Class()

                if theta_dict.get("fraction_axion_ac", 0.0) > 0.0:
                    # --- build AxiCLASS block ---
                    classy_params.update(
                        {
                            "scf_potential": "axion",
                            "n_axion": 3,
                            "log10_axion_ac": theta_dict["log10_axion_ac"],
                            "fraction_axion_ac": theta_dict["fraction_axion_ac"],
                            "scf_parameters": f"{theta_dict['theta_i']},0.0",
                            "scf_evolve_as_fluid": False,
                            "scf_evolve_like_axionCAMB": False,
                            "scf_has_perturbations": True,
                            "attractor_ic_scf": False,
                            "compute_phase_shift": False,
                            "include_scf_in_delta_m": True,
                            "include_scf_in_delta_cb": True,
                            "loop_over_background_for_closure_relation": "yes",
                            "do_shooting": "yes",
                            "do_shooting_scf": "yes",
                        }
                    )
                    # remove w0_fld and wa_fld and Omega_Lambda being set to 0.0
                    classy_params.pop("Omega_Lambda")
                    classy_params.pop("w0_fld")
                    classy_params.pop("wa_fld")

                    M = axiClass()

                # switch to modrec set up (check if not using axiclassy)
                elif any(f"q_{i}" in theta_dict for i in range(1, 8)):
                    # Check if any modrec parameters are provided
                    LOGGER.info("ModRec model detected")

                    # Set up modrec parameters according to CLASS requirements
                    modrec_model = {"zmin": 533.333333, "zmax": 1600, "nfree": 7}

                    # Create pivot points (evenly spaced between zmin and zmax)

                    pivots = np.linspace(
                        modrec_model["zmin"],
                        modrec_model["zmax"],
                        modrec_model["nfree"] + 2,
                    )
                    pivots_str = ",".join(f"{p:.4f}" for p in pivots)

                    # Collect control points (q_1 through q_7)
                    list_of_control_points = []
                    for i in range(1, 8):
                        q_key = f"q_{i}"
                        if q_key in theta_dict:
                            list_of_control_points.append(theta_dict[q_key])
                        else:
                            list_of_control_points.append(0.0)

                    # Create control points string: 0.0, q_1, q_2, ..., q_7, 0.0
                    cp_list = [0.0] + list_of_control_points + [0.0]
                    cp_str = ",".join(f"{c:.4e}" for c in cp_list)

                    # Add modrec recombination settings
                    recombination_settings = {
                        "xe_pert_type": "control",
                        "xe_pert_num": modrec_model["nfree"] + 2,
                        "xe_control_pivots": pivots_str,
                        "zmin_pert": modrec_model["zmin"],
                        "zmax_pert": modrec_model["zmax"],
                        "xe_interp_type": "cubic",
                        "xe_control_is_bounded": "yes",
                        "xe_control_points": cp_str,
                    }

                    classy_params.update(recombination_settings)
                    # Keep w0_fld and wa_fld for modrec model

                if return_sigma8:
                    classy_params["output"] = "tCl,pCl,lCl,mPk"

                if "sigma8" in theta_dict.keys():
                    classy_params["sigma8"] = theta_dict["sigma8"]
                elif "ln10^{10}A_s" in theta_dict.keys():
                    classy_params["ln10^{10}A_s"] = theta_dict["ln10^{10}A_s"]
                else:
                    raise ValueError(
                        "sigma8 or ln10^{10}A_s must be provided in theta_dict"
                    )

                # if both ln10^{10}A_s and sigma8 are provided, use ln10^{10}A_s
                if (
                    "ln10^{10}A_s" in theta_dict.keys()
                    and "sigma8" in theta_dict.keys()
                ):
                    classy_params.pop("sigma8")

                if "h" in theta_dict.keys():
                    classy_params["h"] = theta_dict["h"]
                elif "theta_s_100" in theta_dict.keys():
                    classy_params["theta_s_100"] = theta_dict["theta_s_100"]
                else:
                    raise ValueError("h or theta_s_100 must be provided in theta_dict")

                M.set(classy_params)
                if precise:
                    M.set(precision_parameters)
                M.compute()
                class_computed = True

                if return_sigma8:
                    sigma8 = M.sigma8()

            cl_lensed_class = M.lensed_cl()
            Tcmb0 = M.T_cmb()

            if spec == "tt":
                cl_dict["tt"] = cl_lensed_class["tt"][ellmin:ellmax] * Tcmb0**2

            elif spec == "ee":
                cl_dict["ee"] = cl_lensed_class["ee"][ellmin:ellmax] * Tcmb0**2

            elif spec == "te":
                cl_dict["te"] = cl_lensed_class["te"][ellmin:ellmax] * Tcmb0**2

            # switch to kk being computed by CLASS for the auto spectrum!!
            # elif spec == "kk":
            #     ells = cl_lensed_class["ell"]
            #     cl_dict["kk"] = (
            #         cl_lensed_class["pp"] * (1.0 / 4.0)
            #         * ells**2.0 * (ells + 1.0) ** 2.0
            #     )

        else:
            if not lss_computed:
                # switch to axiclassy set up
                if theta_dict.get("fraction_axion_ac", 0.0) > 0.0:
                    cosmo_ccl = ccl.Cosmology(
                        Omega_c=theta_dict["omega_cdm"] / theta_dict["h"] ** 2,
                        Omega_b=theta_dict["omega_b"] / theta_dict["h"] ** 2,
                        h=theta_dict["h"],
                        sigma8=theta_dict["sigma8"],
                        n_s=theta_dict["n_s"],
                        m_nu=theta_dict["m_ncdm"]
                        * 3,  # bugfix! This needs to be the total neutrino mass!
                        mass_split="equal",  # this is likely my issue!!--
                        # does this split the mass provided
                        Neff=3.044,
                        transfer_function="boltzmann_class",
                        extra_parameters=None,
                        baryonic_effects=None,
                        matter_power_spectrum=matter_power_spectrum,
                        fraction_axion_ac=theta_dict["fraction_axion_ac"],
                        log10_axion_ac=theta_dict["log10_axion_ac"],
                        scf_parameters=f"{theta_dict['theta_i']},0.0",
                    )

                # switch to modrec set up
                elif any(f"q_{i}" in theta_dict for i in range(1, 8)):
                    # Check if any modrec parameters are provided
                    LOGGER.info("ModRec model detected for LSS")
                    cosmo_ccl = ccl.Cosmology(
                        Omega_c=theta_dict["omega_cdm"] / theta_dict["h"] ** 2,
                        Omega_b=theta_dict["omega_b"] / theta_dict["h"] ** 2,
                        h=theta_dict["h"],
                        sigma8=theta_dict["sigma8"],
                        n_s=theta_dict["n_s"],
                        m_nu=theta_dict["m_ncdm"]
                        * 3,  # bugfix! This needs to be the total neutrino mass!
                        mass_split="equal",  # this is likely my issue!!--
                        # does this split the mass provided
                        Neff=3.044,
                        w0=theta_dict.get("w0_fld", -1.0),
                        wa=theta_dict.get("wa_fld", 0.0),
                        transfer_function="boltzmann_class",
                        extra_parameters=None,
                        baryonic_effects=None,
                        matter_power_spectrum=matter_power_spectrum,
                        q_1=theta_dict.get("q_1"),
                        q_2=theta_dict.get("q_2"),
                        q_3=theta_dict.get("q_3"),
                        q_4=theta_dict.get("q_4"),
                        q_5=theta_dict.get("q_5"),
                        q_6=theta_dict.get("q_6"),
                        q_7=theta_dict.get("q_7"),
                    )

                else:
                    cosmo_ccl = ccl.Cosmology(
                        Omega_c=theta_dict["omega_cdm"] / theta_dict["h"] ** 2,
                        Omega_b=theta_dict["omega_b"] / theta_dict["h"] ** 2,
                        h=theta_dict["h"],
                        sigma8=theta_dict["sigma8"],
                        n_s=theta_dict["n_s"],
                        m_nu=theta_dict["m_ncdm"]
                        * 3,  # bugfix! This needs to be the total neutrino mass!
                        mass_split="equal",  # this is likely my issue!!--
                        # does this split the mass provided
                        Neff=3.044,
                        w0=theta_dict["w0_fld"],
                        wa=theta_dict["wa_fld"],
                        transfer_function="boltzmann_camb",
                        extra_parameters=extra_parameters,
                        baryonic_effects=None,
                        matter_power_spectrum=matter_power_spectrum,
                    )

                cl_dict = theory_utils.get_lss_spectra(
                    cosmo_ccl,
                    theta_dict,
                    spectra,
                    cl_dict,
                    ells,
                    path_desi,
                    l_limber=l_limber,
                )
                lss_computed = True

    if binning:
        cl_binned_dict = {
            spec: theory_utils.apply_binning(spec, path2wsp, cl_dict)
            for spec in spectra
        }
        if return_sigma8:
            return cl_binned_dict, cl_dict, sigma8
        else:
            return cl_binned_dict, cl_dict

    else:
        return cl_dict
