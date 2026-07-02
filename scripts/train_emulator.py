import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import tensorflow as tf
from cosmic_toolbox import logger
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from numpy.polynomial import chebyshev as cheb
from UPanda import integrated_model

from multiprobe_framework import emulator, utils

LOGGER = logger.get_logger(__name__)
CMB_COMPONENTS = ("TT", "EE", "BB", "TE")


def _decode_h5_attr(value):
    if isinstance(value, bytes):
        return value.decode()
    return value


def _cmb_component_indices(h5_file, component, ell_min):
    """Return flattened CMB columns for one component from ell_min onward."""
    components = h5_file.attrs.get("cl_components", CMB_COMPONENTS)
    components = tuple(str(_decode_h5_attr(component_name)) for component_name in components)
    component = component.upper()
    if component not in components:
        raise ValueError(
            f"CMB component {component!r} not found in file components {components}"
        )

    n_components = len(components)
    n_cols = h5_file["cls"].shape[1]
    if n_cols % n_components != 0:
        raise ValueError(
            f"CMB cls column count {n_cols} is not divisible by {n_components} components"
        )

    n_ell = n_cols // n_components
    start_ell = max(int(ell_min), 0)
    if start_ell >= n_ell:
        raise ValueError(f"cmb_ell_min={ell_min} leaves no CMB columns")

    component_index = components.index(component)
    return component_index + n_components * np.arange(start_ell, n_ell)


def _read_cls_training_data(h5_file, ntrain, args, indices_train):
    if args.cmb_component is not None:
        if indices_train is not None:
            raise ValueError("Use either --cmb_component or --indices_file, not both")
        indices = _cmb_component_indices(h5_file, args.cmb_component, args.cmb_ell_min)
        LOGGER.info(
            "Using CMB component %s with ell >= %d: %d columns",
            args.cmb_component.upper(),
            args.cmb_ell_min,
            len(indices),
        )
        return h5_file["cls"][:ntrain, indices]

    if indices_train is not None:
        return h5_file["cls"][:ntrain, indices_train]
    return h5_file["cls"][:ntrain, :]


def _filter_training_rows(y_train, x_train, args):
    y_train = np.asarray(y_train)
    if y_train.ndim == 1:
        y_train = y_train.reshape(-1, 1)

    finite_mask = np.all(np.isfinite(y_train), axis=1)
    nonzero_mask = np.any(y_train != 0, axis=1)
    max_abs_mask = np.max(np.abs(y_train), axis=1) <= args.max_output_abs
    mask = finite_mask & nonzero_mask & max_abs_mask

    if args.log_preprocess or args.require_positive_outputs:
        positive_mask = np.all(y_train > 0, axis=1)
        mask &= positive_mask
    else:
        positive_mask = None

    removed = y_train.shape[0] - int(np.sum(mask))
    if removed:
        LOGGER.warning(
            "Removing %d bad rows before training "
            "(non-finite=%d, all-zero=%d, |y|>%g=%d%s)",
            removed,
            int(np.sum(~finite_mask)),
            int(np.sum(~nonzero_mask)),
            args.max_output_abs,
            int(np.sum(~max_abs_mask)),
            (
                f", non-positive={int(np.sum(~positive_mask))}"
                if positive_mask is not None
                else ""
            ),
        )

    return y_train[mask], x_train[mask]


def setup(args):
    parser = argparse.ArgumentParser()

    parser.add_argument("--training_data_file", type=str, required=True)
    parser.add_argument("--ntrain", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True, default=1000)
    parser.add_argument("--log_preprocess", default=False, action="store_true")
    parser.add_argument("--pca_preprocess", default=False, action="store_true")
    parser.add_argument("--npca", type=int, required=False, default=64)
    parser.add_argument(
        "--cheby_preprocess",
        default=False,
        action="store_true",
        help="Use Chebyshev decomposition preprocessing. Transforms C_ell to D_ell, "
             "standardizes per-ell, fits Chebyshev polynomials, and keeps n_cheby coefficients.",
    )
    parser.add_argument(
        "--n_cheby",
        type=int,
        required=False,
        default=256,
        help="Number of Chebyshev coefficients to keep.",
    )
    parser.add_argument(
        "--ell_min",
        type=int,
        required=False,
        default=2,
        help="Minimum ell value for Chebyshev decomposition.",
    )
    parser.add_argument("--model_name", type=str, required=False, default=None)
    parser.add_argument(
        "--verbosity",
        default="warning",
        type=str,
        action="store",
        help="Verbosity level",
    )
    parser.add_argument("--train_bao", default=False, action="store_true")
    parser.add_argument("--train_sne", default=False, action="store_true")
    parser.add_argument("--train_converter", default=False, action="store_true")
    parser.add_argument("--train_on_as", default=False, action="store_true")
    parser.add_argument("--indices_file", type=str, required=False, default=None)
    parser.add_argument(
        "--cmb_component",
        type=str,
        required=False,
        default=None,
        choices=("tt", "ee", "bb", "te", "TT", "EE", "BB", "TE"),
        help="For flattened CMB training data, train only this component.",
    )
    parser.add_argument(
        "--cmb_ell_min",
        type=int,
        required=False,
        default=2,
        help="Minimum ell to keep when --cmb_component is used.",
    )
    parser.add_argument(
        "--max_output_abs",
        type=float,
        required=False,
        default=1.0e20,
        help="Drop rows containing |output| above this value.",
    )
    parser.add_argument(
        "--require_positive_outputs",
        default=False,
        action="store_true",
        help="Drop rows with any non-positive output; automatically applied for --log_preprocess.",
    )
    parser.add_argument(
        "--converter_model_name", type=str, required=False, default=None
    )
    parser.add_argument(
        "--rescale_by_as",
        default=False,
        action="store_true",
        help="Rescale the output by A_s before training",
    )
    parser.add_argument("--train_converter_alone", default=False, action="store_true")
    parser.add_argument(
        "--pipeline_config",
        type=str,
        required=False,
        default=None,
        help="Path to pipeline config for galaxy bias rescaling (e.g., config_fiducial.yaml)",
    )
    parser.add_argument(
        "--spectra_key",
        type=str,
        required=False,
        default="cmb_lensing_act_cross_desi_with_auto",
        help="Key in pipeline config for spectra list (default: cmb_lensing_act_cross_desi_with_auto)",
    )
    parser.add_argument(
        "--train_theta_h",
        default=False,
        action="store_true",
        help="Train theta_s->h emulator: params (theta_s_100, omega_cdm, omega_b, w0, wa) -> h. "
             "Expects theta_h_data.h5 format with params/name and h datasets.",
    )
    parser.add_argument(
        "--path_output",
        type=str,
        required=False,
        default=None,
        help="Directory to save the trained model. Default: multiprobe combined_probes_data/saved_models.",
    )

    args = parser.parse_args(args)
    training_data_file = args.training_data_file
    ntrain = args.ntrain
    epochs = args.epochs
    log_preprocess = args.log_preprocess
    pca_preprocess = args.pca_preprocess
    cheby_preprocess = args.cheby_preprocess
    n_cheby = args.n_cheby
    ell_min = args.ell_min
    model_name = args.model_name
    npca = args.npca
    indices_file = args.indices_file
    converter_model_name = args.converter_model_name
    rescale_by_as = args.rescale_by_as

    # Validate preprocessing options
    if cheby_preprocess and pca_preprocess:
        raise ValueError("Cannot use both --cheby_preprocess and --pca_preprocess (both are basis transforms)")

    if indices_file is not None:
        indices_train = np.loadtxt(indices_file).astype(np.int64)
    else:
        indices_train = None

    data_dir = utils.rel2realpath("../../combined_probes_data")
    path_output = args.path_output if args.path_output is not None else data_dir + "/saved_models"

    # set up logger and print args
    logger.set_logger_level(LOGGER, str(args.verbosity))

    LOGGER.debug(
        "######################## Read in command "
        "line arguments as ############################"
    )
    LOGGER.debug(args)
    LOGGER.debug("####################################################")

    LOGGER.info(f"creating directory {path_output} if it does not exist")
    Path(path_output).mkdir(parents=True, exist_ok=True)

    return (
        training_data_file,
        model_name,
        ntrain,
        epochs,
        log_preprocess,
        pca_preprocess,
        npca,
        cheby_preprocess,
        n_cheby,
        ell_min,
        path_output,
        indices_train,
        converter_model_name,
        rescale_by_as,
        args,
    )


def main(indices, args):
    # check if a GPU is being used by tensorflow
    num_gpus = len(tf.config.experimental.list_physical_devices("GPU"))
    LOGGER.info(f"Num GPUs Available: {num_gpus}")

    for index in indices:
        (
            training_data_file,
            model_name,
            ntrain,
            epochs,
            log_preprocess,
            pca_preprocess,
            npca,
            cheby_preprocess,
            n_cheby,
            ell_min,
            path_output,
            indices_train,
            converter_model_name,
            rescale_by_as,
            args,
        ) = setup(args)

        with h5py.File(training_data_file, "r") as f:
            if args.train_theta_h:
                theta_h_param_names = ['theta_s_100', 'omega_cdm', 'omega_b', 'w0', 'wa']
                n_total = f["h"].shape[0]
                LOGGER.info(f"theta_h format: total samples = {n_total}")
                x_train = np.column_stack([f[f"params/{name}"][:ntrain] for name in theta_h_param_names])
                y_train = f["h"][:ntrain].reshape(-1, 1)
            else:
                LOGGER.info(
                    "total number of training samples: " + str(f["params"].shape[0])
                )
                x_train = f["params"][:ntrain]
                if args.train_bao:
                    y_train = f["bao_dv"][:ntrain]

                elif args.train_sne:
                    y_train = f["sn_dv"][:ntrain]

                elif args.train_converter_alone:
                    y_train = f["converter_dv"][:ntrain]

                else:
                    y_train = _read_cls_training_data(f, ntrain, args, indices_train)

        y_train, x_train = _filter_training_rows(y_train, x_train, args)

        LOGGER.info(f"number of training samples after cleaning: {x_train.shape[0]}")

        if args.train_theta_h:
            param_names = theta_h_param_names
        else:
            param_names = x_train.dtype.names

        # if "sigma8" not in param_names and not args.train_on_as:
        #     LOGGER.info(
        #         "Adding sigma8 to parameter names, assuming this is added to the training data..."
        #     )
        #     param_names = list(param_names) + ["sigma8"]
        # convert back to regular numpy array (skip for theta_h - already regular)
        if not args.train_theta_h:
            x_train = np.column_stack([x_train[name] for name in param_names])

        LOGGER.info(f"x_train shape: {x_train.shape}")


        if "q_1" in param_names:
            if args.model_name not in ["te_modrec", "te_modrec_wide", "te_modrec_v2", "te_modrec_v3"]:
                LOGGER.info("removing any ytrain<0 from training data...")
                mask = np.all(y_train >= 0, axis=1)
                x_train = x_train[mask]
                y_train = y_train[mask]
                LOGGER.info(f"new x_train shape: {x_train.shape}")
                LOGGER.info(f"new y_train shape: {y_train.shape}")

            # Enforce q_i parameter bounds (from modified recombination constraints)
            LOGGER.info("Enforcing q_i parameter bounds...")
            q_bounds = {
                # "q_1": (-0.00117, 0.00222),
                # "q_2": (-0.00321, 0.0029),
                # "q_3": (-0.0182, 0.025),
                # "q_4": (-0.0939, 0.10),
                # "q_5": (-0.290, 0.77),
                # "q_6": (-0.50, 0.44),
                # "q_7": (-0.6, 0.17),
                # "omega_cdm": (0.08, 0.22),
            }
            
            mask = np.ones(len(x_train), dtype=bool)
            for q_param, (q_min, q_max) in q_bounds.items():
                if q_param in param_names:
                    idx = param_names.index(q_param)
                    param_mask = (x_train[:, idx] >= q_min) & (x_train[:, idx] <= q_max)
                    n_removed = np.sum(~param_mask & mask)
                    if n_removed > 0:
                        LOGGER.info(f"  {q_param}: removing {n_removed} samples outside [{q_min}, {q_max}]")
                    mask &= param_mask
            
            x_train = x_train[mask]
            y_train = y_train[mask]
            LOGGER.info(f"After q_i bounds: x_train shape: {x_train.shape}")

        # now remove anywhere that w0>0.5
        if "w0" in param_names:
            LOGGER.info("removing w0 > 0.5 from training data...")
            index = param_names.index("w0")
            mask = x_train[:, index] < 0.5
            x_train = x_train[mask]
            y_train = y_train[mask]
            LOGGER.info(f"new x_train shape: {x_train.shape}")
            LOGGER.info(f"new y_train shape: {y_train.shape}")
            LOGGER.info(f"new param_names: {param_names}")

        # now remove anywhere that fede>0.5
        if "fEDE" in param_names:
            LOGGER.info("removing fEDE > 0.5 from training data...")
            index = param_names.index("fEDE")
            mask = x_train[:, index] < 0.5
            x_train = x_train[mask]
            y_train = y_train[mask]
            LOGGER.info(f"new x_train shape: {x_train.shape}")
            LOGGER.info(f"new y_train shape: {y_train.shape}")
            LOGGER.info(f"new param_names: {param_names}")

        # now remove anywhere that "ln10^{10}A_s">3.5
        if "ln10^{10}A_s" in param_names:
            LOGGER.info("removing ln10^{10}A_s > 3.5 from training data...")
            index = param_names.index("ln10^{10}A_s")
            mask = x_train[:, index] < 3.5
            x_train = x_train[mask]
            y_train = y_train[mask]
            LOGGER.info(f"new x_train shape: {x_train.shape}")
            LOGGER.info(f"new y_train shape: {y_train.shape}")
            LOGGER.info(f"new param_names: {param_names}")

        if "ln10^{10}A_s" in param_names and "sigma8" in param_names:
            if args.train_converter:
                LOGGER.info("Training model to convert sigma8 to ln10^{10}A_s")
                index = param_names.index("ln10^{10}A_s")
                y_train_as = x_train[:, index].reshape(-1, 1)
                # x _train is all other parameters except log10^{10}A_s
                x_train_sigma8 = np.delete(x_train, index, axis=1)

                # remove other non important parametes if present
                # Note: ln10^{10}A_s has already been removed from x_train_sigma8
                # but is still in param_names, so we need to account for this offset
                param_names_list = (
                    param_names.tolist()
                    if isinstance(param_names, np.ndarray)
                    else list(param_names)
                )
                indices_to_remove = []

                # Get the index of ln10^{10}A_s in the original param_names
                as_index = param_names_list.index("ln10^{10}A_s")

                for i, param in enumerate(param_names_list):
                    if param not in [
                        "ln10^{10}A_s",
                        "sigma8",
                        "omega_cdm",
                        "h",
                        "omega_b",
                        "n_s",
                        "w0",
                        "wa",
                        "m_nu",
                        "fEDE",
                        "thetai_scf",
                        "log10z_c",
                        "tau",
                    ]:
                        LOGGER.info(
                            f"removing {param} from training data for the converter - make sure this is ok!"
                        )
                        # Adjust index for x_train_sigma8 (which doesn't have ln10^{10}A_s)
                        x_train_index = i if i < as_index else i - 1
                        if (
                            i != as_index
                        ):  # Skip ln10^{10}A_s as it's not in x_train_sigma8
                            indices_to_remove.append(x_train_index)

                # Remove parameters in reverse order to avoid index shifting
                for index in sorted(indices_to_remove, reverse=True):
                    x_train_sigma8 = np.delete(x_train_sigma8, index, axis=1)

                # Create new param_names_sigma8 list with only the kept parameters
                param_names_sigma8 = [
                    param
                    for param in param_names_list
                    if param != "ln10^{10}A_s"
                    and param
                    in [
                        "sigma8",
                        "omega_cdm",
                        "h",
                        "omega_b",
                        "n_s",
                        "w0",
                        "wa",
                        "m_nu",
                        "fEDE",
                        "thetai_scf",
                        "log10z_c",
                        "tau",
                    ]
                ]
                LOGGER.info(f"Parameters used for converter: {param_names_sigma8}")

                converter_keras_model = integrated_model.create_model(
                    input_dim=x_train_sigma8.shape[1],
                    hidden_layers=[32, 32, 32],
                    output_dim=y_train_as.shape[1],
                )

                # Save converter as standalone model
                if converter_model_name is None:
                    converter_model_name = f"{model_name}_converter"

                # Create a simple integrated model for the converter
                converter_input_scaler = StandardScaler().fit(x_train_sigma8)
                converter_output_scaler = StandardScaler().fit(y_train_as)

                converter_model = integrated_model.IntegratedModel(
                    converter_keras_model,
                    converter_input_scaler,
                    converter_output_scaler,
                    parameter_names=param_names_sigma8,
                    temp_file=f"{path_output}/{converter_model_name}_temp",
                )

                converter_model.train(
                    x_train_sigma8,
                    y_train_as,
                    epochs=200,
                    batch_size=1024,
                    validation_split=0.2,
                )

                # Save the converter model
                converter_model.save(f"{path_output}/{converter_model_name}")
                LOGGER.info(f"Converter model saved as {converter_model_name}")

            if args.train_on_as:
                LOGGER.info("removing sigma8 from training data...")
                index_sigma8 = param_names.index("sigma8")
                x_train = np.delete(x_train, index_sigma8, axis=1)
                param_names = np.delete(param_names, index_sigma8)
                LOGGER.info(f"new x_train shape: {x_train.shape}")
                LOGGER.info(f"new param_names: {param_names}")

            else:
                # remove as from training data
                LOGGER.info("removing ln10^{10}A_s from training data...")
                index = param_names.index("ln10^{10}A_s")
                x_train = np.delete(x_train, index, axis=1)
                param_names = np.delete(param_names, index)
                LOGGER.info(f"new x_train shape: {x_train.shape}")
                LOGGER.info(f"new param_names: {param_names}")

        # Apply A_s rescaling if requested (just A_s, no tau factor)
        as_values = None
        if rescale_by_as and "ln10^{10}A_s" in param_names:
            LOGGER.info("Rescaling ytrain by A_s (no tau factor)")
            # Find the index of ln10^{10}A_s in param_names
            index_as = list(param_names).index("ln10^{10}A_s")
            # Convert ln10^{10}A_s to A_s
            ln_10_10_as = x_train[:, index_as]
            amplitudes = np.exp(ln_10_10_as) * 1e-10
            # Rescale y_train by amplitudes
            y_train = y_train / amplitudes[:, np.newaxis]
            LOGGER.info(f"Rescaled y_train shape: {y_train.shape}")

        if log_preprocess:
            LOGGER.info("log pre-processing")
            # check if there are any 0s in the data
            if np.any(y_train == 0):
                LOGGER.info("0s found in data!!")
            offset = np.amin(y_train, axis=0)
            LOGGER.info(f"offset: {offset}")
            offset[offset > 0] = 0
            y_train = np.log(y_train - 2 * offset)

        else:
            offset = False

        # Chebyshev decomposition preprocessing
        # Good for oscillatory signals like TE spectra
        # Steps: 1) C_ell -> D_ell, 2) Per-ell standardization, 3) Fit Chebyshev polynomials
        if cheby_preprocess:
            from tqdm import tqdm
            
            LOGGER.info("Chebyshev decomposition pre-processing")
            
            y_work = np.asarray(y_train, dtype=np.float64)
            n_samples, n_ells = y_work.shape
            chunk_size = 8192
            
            LOGGER.info(f"Original spectrum length: {n_ells}")
            LOGGER.info(f"Keeping {n_cheby + 1} Chebyshev coefficients")
            
            # ell values
            ells = np.arange(ell_min, ell_min + n_ells, dtype=np.float64)
            ell_max = float(ells[-1])
            
            # D_ell factor (no full y_D allocation)
            ell_factor = ells * (ells + 1) / (2 * np.pi)
            
            # Per-ell stats computed efficiently without full D array
            D_mean = y_work.mean(axis=0) * ell_factor
            D_std = np.maximum(y_work.std(axis=0) * ell_factor, 1e-30)
            
            LOGGER.info(f"D_ell range: [{(y_work * ell_factor).min():.2e}, {(y_work * ell_factor).max():.2e}]")
            
            # Chebyshev basis + pseudoinverse (computed once)
            x_cheb = 2 * (ells - ell_min) / (ell_max - ell_min) - 1
            V = cheb.chebvander(x_cheb, n_cheby)
            V_pinv = np.linalg.pinv(V)  # (n_cheby+1, n_ells)
            
            # Chunked matmul with progress bar
            LOGGER.info(f"Computing Chebyshev coefficients for {n_samples} samples...")
            coeffs = np.empty((n_samples, n_cheby + 1), dtype=np.float64)
            n_chunks = (n_samples + chunk_size - 1) // chunk_size
            for i in tqdm(range(0, n_samples, chunk_size), total=n_chunks, desc="Chebyshev compress"):
                j = min(i + chunk_size, n_samples)
                # Fused: C_ell -> D_ell -> standardized -> coefficients
                coeffs[i:j] = ((y_work[i:j] * ell_factor - D_mean) / D_std) @ V_pinv.T
            
            # Reconstruction check on random subsample
            check_n = min(1000, n_samples)
            idx = np.random.choice(n_samples, check_n, replace=False)
            y_recon = ((coeffs[idx] @ V.T) * D_std + D_mean) / ell_factor
            
            # Error metrics
            abs_err = np.abs(y_work[idx] - y_recon)
            floor = np.maximum(np.percentile(np.abs(y_work[idx]), 5, axis=0), 1e-30)
            rel_err = abs_err / np.maximum(np.abs(y_work[idx]), floor)
            
            LOGGER.info(f"Chebyshev compression: {n_ells} ells -> {n_cheby + 1} coefficients")
            LOGGER.info(f"  Abs err: max={abs_err.max():.2e}, mean={abs_err.mean():.2e}")
            LOGGER.info(f"  Rel err: max={rel_err.max():.2e}, p99={np.percentile(rel_err, 99):.2e}, median={np.median(rel_err):.2e}")
            
            # Min-max scaling of coefficients
            c_min = coeffs.min(axis=0)
            c_denom = np.maximum(coeffs.max(axis=0) - c_min, 1e-30)
            coeffs_scaled = (coeffs - c_min) / c_denom
            
            y_train = coeffs_scaled
            
            LOGGER.info(f"Output shape: {y_train.shape}")
            LOGGER.info(f"Scaled coefficients range: [{y_train.min():.4f}, {y_train.max():.4f}]")
            
            # Store Chebyshev metadata for inverse transform
            cheby_meta = {
                'ell_min': float(ell_min),
                'ell_max': ell_max,
                'ells': ells,
                'ell_factor': ell_factor,
                'n_cheby': n_cheby,
                'V': V,
                'D_mean': D_mean,
                'D_std': D_std,
                'c_min': c_min,
                'c_denom': c_denom,
            }
        else:
            cheby_meta = None

        if pca_preprocess:
            LOGGER.info("PCA pre-processing")
            
            # Memory-efficient PCA: fit on subset, transform in batches
            max_fit_samples = 1_000_000
            n_samples = y_train.shape[0]
            
            if n_samples > max_fit_samples:
                LOGGER.info(f"Fitting PCA on subset of {max_fit_samples} samples (total: {n_samples})")
                fit_indices = np.random.choice(n_samples, size=max_fit_samples, replace=False)
                y_fit_subset = y_train[fit_indices]
            else:
                y_fit_subset = y_train
            
            # Fit scaler on subset
            pca_scaler = StandardScaler().fit(y_fit_subset)
            
            # Normalize subset and fit PCA
            normalized_subset = pca_scaler.transform(y_fit_subset)
            del y_fit_subset  # Free memory
            
            pca = PCA(n_components=npca)
            pca.fit(normalized_subset)
            del normalized_subset  # Free memory
            
            LOGGER.info(f"PCA explained variance: {pca.explained_variance_ratio_}")
            
            # Transform full data in batches to avoid memory spikes
            batch_size_pca = 100_000
            n_batches = (n_samples + batch_size_pca - 1) // batch_size_pca
            y_train_pca = np.empty((n_samples, npca), dtype=np.float32)
            
            for i in range(n_batches):
                start_idx = i * batch_size_pca
                end_idx = min((i + 1) * batch_size_pca, n_samples)
                batch_normalized = pca_scaler.transform(y_train[start_idx:end_idx])
                y_train_pca[start_idx:end_idx] = pca.transform(batch_normalized)
                del batch_normalized  # Free memory each iteration
                
            y_train = y_train_pca
            del y_train_pca  # Free the reference (y_train now points to the data)
            
            rescaling_factor = np.power(pca.explained_variance_, -1)

        else:
            pca = None
            pca_scaler = None
            rescaling_factor = None

        LOGGER.info(f"param_names: {param_names}")

        converter_keras_model = None
        param_names_sigma8 = None

        # Fit scalers on subset if data is large (memory-efficient)
        max_fit_samples = 1_000_000
        n_samples = x_train.shape[0]
        if n_samples > max_fit_samples:
            LOGGER.info(f"Fitting scalers on subset of {max_fit_samples} samples")
            fit_indices = np.random.choice(n_samples, size=max_fit_samples, replace=False)
            input_scaler = StandardScaler().fit(x_train[fit_indices])
            output_scaler = StandardScaler().fit(y_train[fit_indices])
        else:
            input_scaler = StandardScaler().fit(x_train)
            output_scaler = StandardScaler().fit(y_train)

        # Use an appropriately sized network
        if args.train_theta_h:
            # 5 params -> h: 3 layers
            hidden_layers = [128, 128, 64]
            LOGGER.info(f"Using theta_h architecture: {hidden_layers}")
            keras_model = integrated_model.create_model(
                input_dim=x_train.shape[1],
                hidden_layers=hidden_layers,
                output_dim=y_train.shape[1],
            )
        elif args.train_converter_alone:
            # The converter maps ~16 cosmological params to 2 outputs (theta_s_100, ln10^10A_s)
            hidden_layers = [256, 256, 128]
            LOGGER.info(f"Using converter architecture: {hidden_layers}")
            keras_model = integrated_model.create_model(
                input_dim=x_train.shape[1],
                hidden_layers=hidden_layers,
                output_dim=y_train.shape[1],
            )
        else:
            hidden_layers = [512, 512, 512, 512]
            keras_model = integrated_model.create_model(
                input_dim=x_train.shape[1],
                hidden_layers=hidden_layers,
                output_dim=y_train.shape[1],
            )

        # Build galaxy bias config from pipeline config if provided
        # This enables prediction-time bias rescaling (b^2 for autos, b for crosses)
        galaxy_bias_config = None
        if args.pipeline_config is not None:
            pipeline_config = utils.load_config(args.pipeline_config)
            spectra_list = utils.get_spectra_from_config(pipeline_config, args.spectra_key)
            if spectra_list:
                galaxy_bias_config = utils.build_galaxy_bias_config(spectra_list, pipeline_config)
                if galaxy_bias_config:
                    LOGGER.info(f"Galaxy bias config: quadratic={len(galaxy_bias_config.get('quadratic', []))}, "
                               f"linear={len(galaxy_bias_config.get('linear', []))} spectra")
        
        model = integrated_model.IntegratedModel(
            keras_model,
            input_scaler,
            output_scaler,
            offset=offset,
            log_preprocess=log_preprocess,
            cheby_preprocess=cheby_preprocess,
            cheby_meta=cheby_meta,
            parameter_names=param_names,
            temp_file=f"{path_output}/{model_name}_temp",
            pca=pca,
            pca_scaler=pca_scaler,
            rescaling_factor=rescaling_factor,
            rescale_by_as=rescale_by_as and "ln10^{10}A_s" in param_names,
        )
        
        # Set galaxy bias config after model creation
        if galaxy_bias_config:
            model.galaxy_bias_config = galaxy_bias_config
        model.train(
            x_train, y_train, epochs=epochs, batch_size=1024, validation_split=0.2
        )
        model.save(f"{path_output}/{model_name}")

        LOGGER.info("Model saved")

        yield index
