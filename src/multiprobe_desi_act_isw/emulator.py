import numpy as np
import tensorflow as tf
from cosmic_toolbox import logger
from scipy.stats import norm

import os
import sys
from collections import Counter

LOGGER = logger.get_logger(__name__)


class PrintBestValLossCallback(tf.keras.callbacks.Callback):
    """
    Logs the best (lowest) validation loss so far every `log_frequency` epochs.

    Writes output to stderr.
    """

    def __init__(self, log_frequency=50):
        super().__init__()
        self.log_frequency = log_frequency
        self.best_val_loss = float("inf")

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        val_loss = logs.get("val_loss")
        if val_loss is not None:
            # Update best_val_loss if current val_loss is lower
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss

            # Every `log_frequency` epochs, print to stderr
            if (epoch + 1) % self.log_frequency == 0:
                print(
                    f"Epoch {epoch + 1}: best val_loss so far = {self.best_val_loss}",
                    file=sys.stderr,
                )


def sample_from_hypercube(
    lhc, prior_ranges, distributions, cov_file=None, mu_file=None
):
    """
    Samples from a hypercube using a Latin Hypercube design and a given prior
    distribution.

    The prior distribution can be uniform, Gaussian, or multivariate Gaussian.

    :param lhc: Latin Hypercube input from scipy.stats
    :param prior_ranges: List of tuples containing the prior ranges for each
        parameter, either the limits for a uniform distribution
        or the mean and standard deviation for a Gaussian distribution
    :param distributions: The corresponding list of prior distribution to
        sample from (uniform, Gaussian, or multivariate Gaussian)
    :param cov_file: The file containing the covariance matrix for the
        multivariate Gaussian distribution
    :param mu_file: The file containing the mean vector for the multivariate
        Gaussian distribution

    :return: The sampled values from the hypercube
    """
    num_samples, num_params = lhc.shape
    sampled_values = np.zeros((num_samples, num_params))

    # loop over the parameters and prescribe the correct prior

    for i in range(num_params):
        dist = distributions[i]
        if dist == "flat":
            lower_bound, upper_bound = prior_ranges[i]
            parameter_range = upper_bound - lower_bound
            sampled_values[:, i] = (lhc[:, i] * parameter_range) + lower_bound

        elif dist == "gaussian":
            mu, sigma = prior_ranges[i]
            sampled_values[:, i] = norm.ppf(lhc[:, i], loc=mu, scale=sigma)

        else:
            LOGGER.error(
                "Invalid distribution type. Please choose from 'flat' or 'gaussian'."
            )

    return sampled_values


def remove_nan_rows(y_train, x_train):
    """
    Remove rows from data_array that contain any NaN values and remove
    corresponding rows from x_train.

    Parameters:
    - data_array: 2D numpy array of shape (200000, 10185)
    - x_train: 2D numpy array of shape (200000, 47)

    Returns:
    - Cleaned data_array and x_train with rows containing NaN values removed.
    """
    # Use boolean mask instead of np.delete for reliability with structured arrays
    mask = ~np.isnan(y_train).any(axis=1)
    n_removed = np.sum(~mask)

    cleaned_data_array = y_train[mask]
    cleaned_x_train = x_train[mask]

    print(
        f"Removed {n_removed} rows with NaN values from the training data."
    )

    return cleaned_data_array, cleaned_x_train


def remove_zero_rows(y_train, x_train):
    """
    Remove rows from data_array that contain any 0 values and remove
    corresponding rows from x_train.

    Parameters:
    - data_array: 2D numpy array of shape (200000, 10185)
    - x_train: 2D numpy array of shape (200000, 47)

    Returns:
    - Cleaned data_array and x_train with rows containing 0 values removed.
    """
    # Use boolean mask instead of np.delete for reliability with structured arrays
    # zero rows are where an entire row is equal to 0
    mask = ~np.all(y_train == 0, axis=1)
    n_removed = np.sum(~mask)

    cleaned_data_array = y_train[mask]
    cleaned_x_train = x_train[mask]

    print(
        f"Removed {n_removed} rows "
        f"with all 0 values from the training data."
    )

    return cleaned_data_array, cleaned_x_train


def extract_g_indices(spectrum_name):
    """
    Extract 'g' indices from the spectrum name.

    Returns a list of 'g' indices or an empty list if none are found.
    """
    # Check if the spectrum name contains an underscore '_'
    if "_" in spectrum_name:
        prefix, indices_str = spectrum_name.split("_", 1)
        # Split indices_str into individual digits
        indices = [int(digit) for digit in indices_str]
    else:
        prefix = spectrum_name
        indices = []

    # Determine positions of 'g's in the prefix
    g_positions = [pos for pos, char in enumerate(prefix) if char == "g"]

    # If there are no 'g's, return an empty list
    if not g_positions:
        return []

    # Extract corresponding indices
    g_indices = []
    for i in range(len(g_positions)):
        if i < len(indices):
            g_indices.append(indices[i])
        else:
            # If there are fewer indices than 'g's, raise an error
            # or handle appropriately.
            print(f"Warning: Not enough indices for 'g's in spectrum '{spectrum_name}'")
            break
    return g_indices


# Function to get indices range from emulator indices
def get_indices_range(spec, indices_dict):
    low_key = f"{spec}_low"
    high_key = f"{spec}_high"
    if low_key in indices_dict and high_key in indices_dict:
        start_idx = indices_dict[low_key]
        end_idx = indices_dict[high_key]
        indices_range = list(range(start_idx, end_idx))
        return indices_range
    else:
        print(f"Indices for {spec} not found.")
        return []


def prepare_inference(
    spectra,
    experiments,
    emu_path,
    ufalcon_database,
    ufalcon_database_2,
    data_vector_database,
    indices_wl,
    indices_lss,
    indices_lss_desi,
    setup_dict,
    planck_plus_act=False,
    free_amplitudes=False,
    cmb_lensing_cutoff=1,
    minimizer=False,
    is_jax=True,
):
    """
    Prepare the inference for the given spectra and experiments.

    :param spectra: The list of spectra to be used for the inference
    :param experiments: The list of experiments to be used for the inference
    :param emu_path: The path to the directory storing the emulators
    :param ufalcon_database: The path to the ufalcon database
    :param data_vector_database: The path to the data vector database
    :param indices_wl: The indices for the weak lensing spectra
    :param indices_lss: The indices for the large scale structure spectra
    :param indices_lss_desi: The indices for the large scale structure spectra
                             for DESI emulator

    :return: The list of emulator models and additional arguments for the
             inference
    """

    (
        tt_emu,
        te_emu,
        ee_emu,
        kk_emu,
        wl_emu,
        lss_no_wl_emu,
        bao_emu,
        sne_emu,
        act_desi_emu,
        bao_dr2_emu,
    ) = load_emulators(emu_path, is_jax)

    wl_spectra = set(setup_dict["wl"])
    lss_no_wl_spectra = set(setup_dict["lss_no_wl"])
    act_desi_spectra = set(setup_dict["cmb_lensing_act_cross_desi"])

    emu_model_list = []
    LOGGER.info(
        "Preparing inference for spectra: %s and experiments: %s", spectra, experiments
    )

    if "tt" in spectra:
        emu_model_list.append([tt_emu, te_emu, ee_emu])

        # Add extra models for lollipop pr4 evaluation.
        if "lollipop" in experiments:
            LOGGER.info("Adding lollipop pr4 models")
            emu_model_list.append([tt_emu, te_emu, ee_emu])

        # Add extra models for wmap lowl evaluation.
        if "wmap" in experiments:
            LOGGER.info("Adding wmap lowl models")
            emu_model_list.append([tt_emu, te_emu, ee_emu])

        if "planck_2018_for_act" in experiments:
            LOGGER.info("Adding planck 2018 lowell (wmap-like selection) for act")
            emu_model_list.append([tt_emu, te_emu, ee_emu])

        if "planck_2018_for_act_dr6" in experiments:
            LOGGER.info("Adding planck 2018 lowell (wmap-like selection) for act")
            emu_model_list.append([tt_emu, te_emu, ee_emu])

        if planck_plus_act:
            LOGGER.info("Adding planck full ell plus act")
            emu_model_list.append([tt_emu, te_emu, ee_emu])

        if (
            ("act_dr4" in experiments)
            and ("planck_2018_highell_lowell" in experiments)
            and not planck_plus_act
        ):
            LOGGER.info("act plus planck with lowl ee")
            emu_model_list.append([tt_emu, te_emu, ee_emu])

        if ("act_dr6" in experiments) and ("hillipop" in experiments):
            LOGGER.info("Planck PR4 + ACT DR6")
            emu_model_list.append([tt_emu, te_emu, ee_emu])

        if "planck_sroll2_lowell_ee" in experiments:
            LOGGER.info(
                "adding sroll2 lowl ee - "
                "make sure this is last in your CMB experiments list!"
            )
            emu_model_list.append([ee_emu])

    wl_alone = False
    lss_no_wl_alone = False
    wl_and_lss = False
    act_lensing_cross = False
    act_lensing_cross_with_kids = False

    # Some logic to deal with kk case- whether to include by itself or
    # integrated with lss or in 'kaka' in spectra.

    if "kk" in spectra or "kaka" in spectra:
        if len(spectra) == 4 or len(spectra) == 1:
            emu_model_list.append([kk_emu])
            print("yes kk alone")

        else:
            if (
                (set(spectra) & wl_spectra)
                and not (set(spectra) & lss_no_wl_spectra)
                and not (set(spectra) & act_desi_spectra)
            ):
                emu_model_list.append([wl_emu, kk_emu])
                wl_alone = True
                print("yes wl alone")

            if (set(spectra) & lss_no_wl_spectra) and not (set(spectra) & wl_spectra):
                emu_model_list.append([lss_no_wl_emu, kk_emu])
                lss_no_wl_alone = True
                print("yes lss alone")

            if (set(spectra) & lss_no_wl_spectra) and (set(spectra) & wl_spectra):
                emu_model_list.append([wl_emu, lss_no_wl_emu, kk_emu])
                wl_and_lss = True
                print("yes wl and lss")

            if set(spectra) & act_desi_spectra:
                if "gg_11" not in spectra:
                    emu_model_list.append([act_desi_emu, kk_emu])
                    act_lensing_cross = True
                    print("yes act_desi and kk")
                    act_lensing_cross_with_kids = False
                else:
                    print("kids and act desi")
                    act_lensing_cross = True
                    act_lensing_cross_with_kids = True
                    emu_model_list.append([act_desi_emu, wl_emu, kk_emu])

    else:
        if (set(spectra) & wl_spectra) and not (set(spectra) & lss_no_wl_spectra):
            emu_model_list.append([wl_emu])
            wl_alone = True

        if (set(spectra) & lss_no_wl_spectra) and not (set(spectra) & wl_spectra):
            emu_model_list.append([lss_no_wl_emu])
            lss_no_wl_alone = True

        if (set(spectra) & lss_no_wl_spectra) and (set(spectra) & wl_spectra):
            emu_model_list.append([wl_emu, lss_no_wl_emu])
            wl_and_lss = True

        if set(spectra) & act_desi_spectra:
            emu_model_list.append([act_desi_emu])
            act_lensing_cross = True
            print("yes act_desi alone")

    # if DESI lrgs in spectra need to add the indices for the shot noise marginalization
    if (
        "dd_11" in spectra
        or "dd_22" in spectra
        or "dd_33" in spectra
        or "dd_44" in spectra
    ):
        indices_shot = [
            [np.arange(5), np.arange(5, 10), np.arange(10, 15), np.arange(15, 20)]
        ]
    else:
        indices_shot = [[], [], [], [], [], [], [], []]  # No shot noise marginalization

    if act_lensing_cross_with_kids:
        indices_shot = [
            [np.arange(5), np.arange(5, 10), np.arange(10, 15), np.arange(15, 20)],
            [],
        ]

    indices_list_lss = []
    indices_list_wl = []
    indices_list_desi = []

    # Initialize lists for each mg_i (1 to 5)
    if free_amplitudes:
        indices_mg_linear_wl = [[] for _ in range(5)]  # For mg_1 to mg_5 linear terms
        indices_mg_squared_wl = [[] for _ in range(5)]  # For mg_1 to mg_5 squared terms
        indices_mg_linear_lss = [[] for _ in range(5)]
        indices_list_k_cross = []
        indices_list_t_cross = []
    else:
        indices_list_mg = None
        indices_list_k_cross = None
        indices_list_t_cross = None

    if act_lensing_cross:
        indices_list_ka_cross = []
    else:
        indices_list_ka_cross = None

    for spec in spectra:
        if spec not in ["tt", "te", "ee", "kk", "kaka"]:
            if spec.startswith("g"):
                indices_list_wl.extend(
                    np.arange(
                        indices_wl[f"{spec}_low"], indices_wl[f"{spec}_high"]
                    ).tolist()
                )
            elif set(spectra) & act_desi_spectra:
                indices_list_desi.extend(
                    np.arange(
                        indices_lss_desi[f"{spec}_low"],
                        indices_lss_desi[f"{spec}_high"],
                    ).tolist()
                )
            elif set(spectra) & lss_no_wl_spectra:
                indices_list_lss.extend(
                    np.arange(
                        indices_lss[f"{spec}_low"], indices_lss[f"{spec}_high"]
                    ).tolist()
                )
            else:
                raise ValueError(
                    f"Spectrum {spec} not found in any of the emulators - "
                    "check the spectra and experiments"
                )

        if free_amplitudes:
            if spec not in ["tt", "te", "ee", "kk"]:
                if spec.startswith("k") and not spec.startswith("ka"):
                    indices_list_k_cross.extend(
                        np.arange(
                            indices_lss[f"{spec}_low"], indices_lss[f"{spec}_high"]
                        ).tolist()
                    )

                if "t" in spec:
                    if indices_lss_desi[f"{spec}_low"] is not None:
                        indices_list_t_cross.extend(
                            np.arange(
                                indices_lss_desi[f"{spec}_low"],
                                indices_lss_desi[f"{spec}_high"],
                            ).tolist()
                        )
                    else:
                        indices_list_t_cross.extend(
                            np.arange(
                                indices_lss[f"{spec}_low"], indices_lss[f"{spec}_high"]
                            ).tolist()
                        )
                # Decide which emulator indices to use

                if f"{spec}_low" in indices_wl:
                    indices_dict = indices_wl
                    indices_mg_linear = indices_mg_linear_wl
                    indices_mg_squared = indices_mg_squared_wl
                elif f"{spec}_low" in indices_lss:
                    indices_dict = indices_lss
                    indices_mg_linear = indices_mg_linear_lss
                else:
                    # If the spectrum is not found, skip it or handle the error
                    print(f"Spectrum {spec} not found in emulator indices.")
                    continue

                # Get the indices range for this spectrum
                indices_range = get_indices_range(spec, indices_dict)
                if not indices_range:
                    continue  # Skip if indices not found

                # Extract 'g' indices
                g_indices = extract_g_indices(spec)
                # Count occurrences of each 'g' index
                g_counter = Counter(g_indices)

                # Add indices to the appropriate lists
                for g_idx, count in g_counter.items():
                    if 1 <= g_idx <= 5:
                        idx = g_idx - 1  # Adjust for zero-based indexing
                        if count == 1:
                            indices_mg_linear[idx].extend(indices_range)
                        elif count == 2:
                            indices_mg_squared[idx].extend(indices_range)
                        else:
                            print(
                                f"Unexpected count {count} "
                                f"for g index {g_idx} in {spec}"
                            )
                    else:
                        print(f"g index {g_idx} out of range in {spec}")

        if act_lensing_cross:
            if "ka" in spec:
                if spec not in ["kaka"]:
                    indices_list_ka_cross.extend(
                        np.arange(
                            indices_lss_desi[f"{spec}_low"],
                            indices_lss_desi[f"{spec}_high"],
                        ).tolist()
                    )

            print("indices list ka cross", indices_list_ka_cross)

    if act_lensing_cross:
        indices_list_ka_cross = [indices_list_ka_cross]
    if act_lensing_cross_with_kids:
        indices_list_ka_cross = [indices_list_ka_cross, []]

    print("indices ka_cross", indices_list_ka_cross)

    indices_list_mg = None
    indices_list = None
    if wl_alone:
        indices_list = [indices_list_wl]
        if free_amplitudes:
            print("indices list mg linear", indices_mg_linear_wl)
            print("indices list mg squared", indices_mg_squared_wl)
            indices_list_mg = [[indices_mg_linear_wl, indices_mg_squared_wl]]
            indices_list_k_cross = [[]]
            indices_list_t_cross = [[]]

    if lss_no_wl_alone:
        indices_list = [indices_list_lss]
        if free_amplitudes:
            indices_list_mg = [[indices_mg_linear_lss, [[] for _ in range(5)]]]
            indices_list_k_cross = [indices_list_k_cross]
            indices_list_t_cross = [indices_list_t_cross]

    if wl_and_lss:
        indices_list = [indices_list_wl, indices_list_lss]
        if free_amplitudes:
            indices_list_mg = [
                [indices_mg_linear_wl, indices_mg_squared_wl],
                [indices_mg_linear_lss, [[] for _ in range(5)]],
            ]
            indices_list_k_cross = [[], indices_list_k_cross]
            indices_list_t_cross = [[], indices_list_t_cross]
            print("indices_list_mg", indices_list_mg)
            print("indices_list_k_cross", indices_list_k_cross)
            print("indices_list_t_cross", indices_list_t_cross)

    if act_lensing_cross:
        indices_list = [indices_list_desi]
        print("setting indices list k cross to none for act lensing cross")
        indices_list_k_cross = None
        indices_list_t_cross = [indices_list_t_cross]

    if act_lensing_cross_with_kids:
        indices_list = [indices_list_desi, indices_list_wl]
        indices_list_k_cross = None
        indices_list_t_cross = [indices_list_t_cross]

    if free_amplitudes:
        apply_act_temperature_rescaling = True
        apply_hillipop_pol_rescaling = True
        apply_hillipop_temperature_rescaling = True
        apply_kappa_rescaling = True
        apply_planck_pol_rescaling = True
        apply_planck_temperature_rescaling = True
        apply_wmap_temperature_rescaling = True
        apply_wmap_polarization_rescaling = True

    else:
        apply_act_temperature_rescaling = False
        apply_hillipop_pol_rescaling = False
        apply_hillipop_temperature_rescaling = False
        apply_kappa_rescaling = False
        apply_planck_pol_rescaling = False
        apply_planck_temperature_rescaling = False
        apply_wmap_temperature_rescaling = False
        apply_wmap_polarization_rescaling = False

    # finally if you want to include BAO data add this emulator in at the last
    # position of the list

    if "desi_bao_2024" in experiments:
        emu_model_list.append([bao_emu])

    if "desi_bao_dr2" in experiments:
        emu_model_list.append([bao_dr2_emu])

    if "pantheon_plus" in experiments:
        # assert that this is the last member of the list
        try:
            assert experiments[-1] == "pantheon_plus"
        except AssertionError:
            LOGGER.error("pantheon_plus must be the last experiment in the list")
            raise
        emu_model_list.append([sne_emu])

    print("emulator list", emu_model_list)

    additional_args = {
        "ufalcon_database": ufalcon_database,
        "ufalcon_database_2": ufalcon_database_2,
        "data_vector_database": data_vector_database,
        "indices_list": indices_list,
        "bump_vector_list": None,
        "spectra": [spec for spec in spectra if spec not in ["tt", "te", "ee"]],
        "add_lowell": True,  # planck lowl added
        "add_lowell_tt": True,  # hillipop lowl added
        "lens_exp": False,
        "integrated_model": True,
        "add_kk_official": True,
        "cut_cmblensing_indices": True,
        "cmb_lensing_cutoff": cmb_lensing_cutoff,  # NEW ADDITION- be careful with this
        "indices_list_mg": indices_list_mg,
        "apply_act_temperature_rescaling": apply_act_temperature_rescaling,
        "apply_planck_pol_rescaling": apply_planck_pol_rescaling,
        "apply_hillipop_pol_rescaling": apply_hillipop_pol_rescaling,
        "apply_hillipop_temperature_rescaling": apply_hillipop_temperature_rescaling,
        "apply_kappa_rescaling": apply_kappa_rescaling,
        "apply_planck_temperature_rescaling": apply_planck_temperature_rescaling,
        "apply_wmap_temperature_rescaling": apply_wmap_temperature_rescaling,
        "apply_wmap_polarization_rescaling": apply_wmap_polarization_rescaling,
        "indices_list_k_cross": indices_list_k_cross,
        "indices_list_t_cross": indices_list_t_cross,
        "mc_norm_file": os.path.join(
            os.path.dirname(__file__),
            "../../combined_probes_data/survey_data/mc_norm_mean_dict_ka_desi.pkl",
        ),
        "indices_shot": indices_shot,
        "indices_list_ka_cross": indices_list_ka_cross,
    }

    if "tt" not in spectra:
        additional_args["cmb_marginalized"] = True

    if minimizer:
        additional_args["adam_steps"] = 8000

    return emu_model_list, additional_args


def _load_single_emulator(filepath, is_jax=False):
    """Load a single emulator, auto-detecting model type (CNN or TensorFlow).

    Args:
        filepath: Full path to emulator (without extension).
        is_jax: Whether to use JAX backend for TensorFlow models.

    Returns:
        Loaded emulator object (IntegratedModelCNN or IntegratedModel).
    """
    # Check if it's a CNN model (has _params.msgpack file)
    if os.path.exists(filepath + "_params.msgpack"):
        from UPanda import integrated_model_cnn
        emu = integrated_model_cnn.IntegratedModelCNN()
        emu.restore(filepath)
        LOGGER.info(f"Loaded CNN model from {filepath}")
        return emu
    else:
        # Existing TensorFlow/JAX model
        if is_jax:
            from UPanda import integrated_model_jax as integrated_model
        else:
            from UPanda import integrated_model
        emu = integrated_model.IntegratedModel(None, None, None, None)
        emu.restore(filepath)
        return emu


def load_emulators(emu_path, is_jax=False):
    """
    Load the emulators for the weak lensing and large scale structure spectra.

    Auto-detects model type (CNN+attention or TensorFlow) based on saved files:
    - CNN models: {name}_params.msgpack + {name}_cnn.pkl
    - TensorFlow models: {name}_model.h5 + {name}.pkl

    :param emu_path: The path to the directory storing the emulators
    :param is_jax: Whether to use JAX backend for TensorFlow models

    :return: The emulators, if they are not found then an empty emulator object
             is returned
    """
    if is_jax:
        from UPanda import integrated_model_jax as integrated_model
    else:
        from UPanda import integrated_model
    LOGGER.info("Loading emulators")

    # Helper to load with auto-detection, falling back to empty model on failure
    def _try_load(name):
        filepath = os.path.join(emu_path, name)
        try:
            return _load_single_emulator(filepath, is_jax)
        except Exception as e:
            LOGGER.warning(f"No {name} emulator found or loading issue: {e}")
            return integrated_model.IntegratedModel(None, None, None, None)

    lss_no_wl_emu = _try_load("lss_no_wl_emu")
    wl_emu = _try_load("wl_emu")
    tt_emu = _try_load("tt_emu")
    te_emu = _try_load("te_emu")
    ee_emu = _try_load("ee_emu")
    kk_emu = _try_load("kk_emu")
    bao_emu = _try_load("bao_emu")
    sne_emu = _try_load("sne_emu")
    act_desi_emu = _try_load("act_desi_emu")
    bao_dr2_emu = _try_load("bao_dr2_emu")

    return (
        tt_emu,
        te_emu,
        ee_emu,
        kk_emu,
        wl_emu,
        lss_no_wl_emu,
        bao_emu,
        sne_emu,
        act_desi_emu,
        bao_dr2_emu,
    )
