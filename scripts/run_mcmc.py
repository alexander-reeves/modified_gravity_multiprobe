import tensorflow as tf

tf.config.experimental.set_visible_devices([], "GPU")
import os  # noqa: E402

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # only grab what you need
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.80"  # cap pre-alloc to 80% of total
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "cuda_malloc_async"
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
from jax import config  # noqa: E402

config.update("jax_enable_x64", True)
import UPanda.config as config  # noqa: E402

config.set_jax_enabled(True)  # Enable JAX by setting the config Class
import argparse  # noqa: E402
import gc  # noqa: E402
import subprocess  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import UPanda  # noqa: E402
import yaml  # noqa: E402
from cosmic_toolbox import logger  # noqa: E402

from multiprobe_framework import emulator, utils  # noqa: E402
from UPanda import run_panda

LOGGER = logger.get_logger(__name__)


def log_gpu_memory(message="Current GPU memory usage"):
    """Run nvidia-smi and log the full output."""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, check=True
        )
        LOGGER.info(f"{message}:\n{result.stdout}")
    except (subprocess.SubprocessError, FileNotFoundError) as e:
        LOGGER.warning(f"Failed to run nvidia-smi: {e}")


def clear_gpu_memory():
    """Aggressively clear all GPU memory."""
    # Run Python garbage collection
    gc.collect()

    # Clear JAX memory
    try:
        import jax

        jax.clear_caches()
        LOGGER.info("JAX caches cleared")

        # More aggressive approach if available
        try:
            from jax.experimental import clear_backends

            clear_backends()
            LOGGER.info("JAX backends cleared")
        except ImportError:
            pass
    except Exception as e:
        LOGGER.warning(f"Error clearing JAX memory: {e}")

    # Try to force CUDA memory release
    try:
        # This is a more aggressive approach - restart the JAX runtime
        import os

        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

        # Force Python to release memory
        import sys

        if hasattr(sys, "exc_clear"):
            sys.exc_clear()
    except Exception as e:
        LOGGER.warning(f"Error during aggressive memory clearing: {e}")

    # Run garbage collection again
    gc.collect()

    # Log memory state after clearing
    log_gpu_memory("GPU memory after clearing")


def setup(args):
    parser = argparse.ArgumentParser(description="Run MCMC with emulator")

    parser.add_argument("--nwalkers", type=int, default=100)
    parser.add_argument("--nsteps", type=int, default=100)
    parser.add_argument("--filename_config_mcmc", type=str, default="config.yaml")
    parser.add_argument(
        "--filename_config_indices",
        type=str,
        default="emulator_lss_indices.yaml",
    )
    parser.add_argument("--config_pipeline", type=str, default="config_fiducial.yaml")
    parser.add_argument("--emu_path", type=str, default="/saved_models/")
    parser.add_argument("--chain_dir", type=str, default="./")
    parser.add_argument("--chain_name", type=str, default=None)
    parser.add_argument("--sampler", type=str, default="emcee")
    parser.add_argument("--log_dir_un", type=str, default=None)
    parser.add_argument("--resume_un", type=str, default="subfolder")
    parser.add_argument(
        "--planck_plus_act",
        action="store_true",
    )

    parser.add_argument(
        "--add_lowl_ee",
        action="store_true",
        help="add lowl EE to the analysis",
    )

    parser.add_argument(
        "--remove_intermediate",
        action="store_true",
        help="do add intermediate ells to the ACT CMB likelihood",
    )

    parser.add_argument(
        "--ufalcon_database",
        type=str,
        default="/UFalcon_cls/ufalcon_spectra_noise=True_masking=True_num_reals=3000_apo1.0_nside2048test2_final_cov_kk_variations.hdf5",
    )

    parser.add_argument(
        "--ufalcon_database_2",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--no_lowell_ee",
        action="store_true",
        help="dont add low ell EE to the analysis",
    )

    parser.add_argument(
        "--data_vector_database",
        type=str,
        default="/data_cls/ufalcon_spectrafiducial_2048.hdf5",
    )
    parser.add_argument("--apply_indices_to_dv", action="store_true")
    parser.add_argument("--apply_indices_to_cov", action="store_true")
    parser.add_argument("--no_lowell", action="store_true")

    parser.add_argument(
        "--clip_cmb_index",
        type=int,
        default=None,
        help="where to clip the specific CMB experiment index",
    )

    parser.add_argument(
        "--clip_lensing_cutoff",
        type=int,
        default=2,
        help="where to clip the specific CMB lensing low ell bins",
    )

    parser.add_argument(
        "--input_bmin",
        type=int,
        default=None,
        help="input bmin for the ACT likelihood",
    )

    parser.add_argument("--kl_prior", action="store_true")

    parser.add_argument("--kog_prior", action="store_true")

    parser.add_argument("--compressed_hillipop", action="store_true")

    parser.add_argument("--pr4_actdr6", action="store_true")

    parser.add_argument("--need_sigma8", action="store_true")

    parser.add_argument(
        "--path_converter",
        type=str,
        default=None,
        help="Path to the converter model for theta_s/A_s -> sigma8",
    )

    parser.add_argument(
        "--need_theta_s",
        action="store_true",
        help="Sample in (h, sigma8) and convert to (theta_s_100, ln10^{10}A_s) for CMB emulators",
    )

    parser.add_argument(
        "--path_converter_h_to_theta_s",
        type=str,
        default=None,
        help="Path to the converter model for (h, sigma8) -> (theta_s_100, ln10^{10}A_s)",
    )

    parser.add_argument(
        "--need_sigma8_to_As",
        action="store_true",
        help="Sample in sigma8 and convert to ln10^{10}A_s for CMB emulators",
    )

    parser.add_argument(
        "--path_converter_sigma8_to_As",
        type=str,
        default=None,
        help="Path to the converter model for sigma8 -> ln10^{10}A_s",
    )

    parser.add_argument("--free_amplitudes", action="store_true")

    data_dir = utils.rel2realpath("../../combined_probes_data")

    args = parser.parse_args(args)

    nwalkers = args.nwalkers
    nsteps = args.nsteps
    filename_config_mcmc = args.filename_config_mcmc
    chain_dir = args.chain_dir
    chain_name = args.chain_name
    sampler = args.sampler
    log_dir_un = args.log_dir_un
    resume_un = args.resume_un
    emu_path = args.emu_path
    ufalcon_database = args.ufalcon_database
    ufalcon_database_2 = args.ufalcon_database_2
    data_vector_database = args.data_vector_database

    ufalcon_database = data_dir + ufalcon_database

    if ufalcon_database_2 is not None:
        ufalcon_database_2 = data_dir + ufalcon_database_2

    data_vector_database = data_dir + data_vector_database
    emu_path = data_dir + emu_path

    path_config_pipeline = utils.rel2realpath(
        f"../../configs/pipeline_configs/{args.config_pipeline}"
    )

    path_config_indices = utils.rel2realpath(
        f"../../configs/emulator_configs/{args.filename_config_indices}"
    )

    with open(path_config_pipeline) as f:
        config_pipeline = yaml.safe_load(f)
        setup_dict = config_pipeline["analysis_setup"]

    # open emulator config and extract indices_lss and indices_wl
    with open(path_config_indices) as f:
        config_indices = yaml.safe_load(f)
        indices_lss = config_indices["emulator_indices_lss"]
        indices_wl = config_indices["emulator_indices_wl"]
        indices_lss_desi = config_indices["emulator_indices_lss_desi"]

    return (
        filename_config_mcmc,
        indices_lss,
        indices_wl,
        indices_lss_desi,
        chain_dir,
        nwalkers,
        nsteps,
        chain_name,
        sampler,
        log_dir_un,
        resume_un,
        emu_path,
        ufalcon_database,
        ufalcon_database_2,
        data_vector_database,
        setup_dict,
        args,
    )


def main(indices, args):
    (
        filename_config_mcmc,
        indices_lss,
        indices_wl,
        indices_lss_desi,
        chain_dir,
        nwalkers,
        nsteps,
        chain_name,
        sampler,
        log_dir_un,
        resume_un,
        emu_path,
        ufalcon_database,
        ufalcon_database_2,
        data_vector_database,
        setup_dict,
        args,
    ) = setup(args)

    # load the config file
    with open(filename_config_mcmc) as f:
        config = yaml.safe_load(f)
        spectra = config["spectra_list"][0]
        LOGGER.info(f"spectra:{spectra}")
        experiments = list(config["experiments_list"])[0]
        LOGGER.info(f"experiments list:{experiments}")

    # from jax.lib import xla_bridge

    # check what device jax sees
    # try:
    #     os.environ["JAX_PLATFORMS"] = "gpu"  # set to gpu by default
    #     print("CHECK GPU:", xla_bridge.get_backend().platform)
    #     jax_config.update('jax_platform_name', 'gpu')
    #     LOGGER.info(f"jax sees device: {xla_bridge.get_backend().platform}")

    # except Exception as e:
    #     LOGGER.info(f"Got exception {e} when trying to get jax backend platform")
    #     LOGGER.info(
    #         "assuming jax sees cpu and setting environment variable accordingly"
    #     )
    #     os.environ["JAX_PLATFORMS"] = "cpu"

    # print("CHECK GPU:", xla_bridge.get_backend().platform)

    for index in indices:
        LOGGER.info(f"Starting inference for index {index}")

        emu_model_list, additional_args = emulator.prepare_inference(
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
            args.planck_plus_act,
            args.free_amplitudes,
            args.clip_lensing_cutoff,
        )

        if (args.planck_plus_act) or (args.no_lowell_ee):
            additional_args[
                "add_lowell"
            ] = False  # dont want planck lowl EE for this analysis
            additional_args["with_planck"] = True

        if args.apply_indices_to_dv:
            additional_args["apply_indices_to_dv"] = True

        if args.apply_indices_to_cov:
            additional_args["apply_indices_to_cov"] = True

        if args.clip_cmb_index is not None:
            additional_args["clip_cmb_index"] = args.clip_cmb_index

        if args.add_lowl_ee:
            additional_args["add_lowell_ee"] = True

        if args.remove_intermediate:
            additional_args["remove_intermediate"] = True

            if args.input_bmin is not None:
                additional_args["input_bmin"] = args.input_bmin

        if args.no_lowell:
            additional_args["add_lowl"] = False
            additional_args["add_lowl_tt"] = False

        if args.pr4_actdr6:
            additional_args["ell_cuts"] = {
                "TT": [2000, 6500],
                "TE": [1000, 6500],
                "EE": [1000, 6500],
            }
            additional_args["lmax"] = {"TT": 2000, "TE": 1000, "EE": 1000}

        if args.need_sigma8 and args.path_converter is not None:
            # Use auto-detecting loader that handles both TensorFlow and CNN models
            converter = emulator._load_single_emulator(args.path_converter, is_jax=True)
            additional_args["need_sigma8"] = True
            additional_args["converter_model"] = converter
            LOGGER.info(f"Loaded sigma8 converter from {args.path_converter}")

        # Load converter for (h, sigma8) -> (theta_s_100, ln10^{10}A_s)
        # Use this when sampling in h/sigma8 but CMB emulators expect theta_s/A_s (e.g., ModRec)
        if args.need_theta_s and args.path_converter_h_to_theta_s is not None:
            # Use auto-detecting loader that handles both TensorFlow and CNN models
            converter_h_to_theta_s = emulator._load_single_emulator(
                args.path_converter_h_to_theta_s, is_jax=True
            )
            additional_args["need_theta_s"] = True
            additional_args["converter_h_to_theta_s"] = converter_h_to_theta_s
            LOGGER.info(
                f"Loaded (h, sigma8) -> (theta_s, A_s) converter from {args.path_converter_h_to_theta_s}"
            )

        # Load converter for sigma8 -> ln10^{10}A_s
        # Use this when sampling in sigma8 but CMB emulators expect ln10^{10}A_s
        if args.need_sigma8_to_As and args.path_converter_sigma8_to_As is not None:
            converter_sigma8_to_As = emulator._load_single_emulator(
                args.path_converter_sigma8_to_As, is_jax=True
            )
            additional_args["need_sigma8_to_As"] = True
            additional_args["converter_sigma8_to_As"] = converter_sigma8_to_As
            LOGGER.info(
                f"Loaded sigma8 -> A_s converter from {args.path_converter_sigma8_to_As}"
            )

        # Clear JAX memory and show full nvidia-smi output before starting inference
        clear_gpu_memory()

        LOGGER.info(f"SAMPLER: {sampler}")

        if sampler == "jaxns":
            additional_args["jaxns_json_filename"] = (
                chain_dir + f"/nested_chains_{chain_name}.json"
            )
            additional_args["jaxns_nlive"] = 100  # for quick testing

        if args.kl_prior:
            additional_args["kl_prior"] = True

        if args.kog_prior:
            additional_args["kog_prior"] = True

        if args.compressed_hillipop:
            binning_matrix = (
                np.load(
                    "/cluster/work/refregier/alexree/local_packages/upanda/src/UPanda/likelihoods/data/planck_pr4_hillipop/binning_matrix.npy",
                    allow_pickle=True,
                )
                .item()
                .toarray()
            )
            additional_args["binning_matrix"] = jnp.array(binning_matrix)
            additional_args["binned_invkll"] = jnp.array(
                np.load(
                    "/cluster/work/refregier/alexree/local_packages/upanda/src/UPanda/likelihoods/data/planck_pr4_hillipop/binned_invkll.npy"
                )
            )

        LOGGER.info("Running MCMC with the following additional arguments: ")
        for key, value in additional_args.items():
            LOGGER.info(f"{key}: {value}")

        from UPanda import config as panda_config

        panda_config.set_jax_enabled(True)  # Enable JAX by setting the config Class

        # Run MCMC - nautilus returns 3 values, others return 2
        if sampler == "nautilus":
            params_chain, loglike, sampler_naut = run_panda.run_mcmc(
                total_emu_model_list=emu_model_list,
                experiments_list=experiments,
                compression_list=[[], [], [], [], [], [], [], []],
                filename_config=filename_config_mcmc,
                n_samples=nsteps,
                n_walkers=nwalkers,
                sampler=sampler,
                additional_args=additional_args,
                log_dir=log_dir_un,
                resume_un=resume_un,
            )
        else:
            params_chain, loglike = run_panda.run_mcmc(
                total_emu_model_list=emu_model_list,
                experiments_list=experiments,
                compression_list=[[], [], [], [], [], [], [], []],
                filename_config=filename_config_mcmc,
                n_samples=nsteps,
                n_walkers=nwalkers,
                sampler=sampler,
                additional_args=additional_args,
                log_dir=log_dir_un,
                resume_un=resume_un,
            )

        if sampler == "emcee":
            if chain_name is not None:
                np.save(chain_dir + f"/chains_{chain_name}", params_chain)
                np.save(chain_dir + f"/loglikes_{chain_name}", loglike)

            else:
                np.save(chain_dir + f"/chains_exps:{experiments}", params_chain)
                np.save(chain_dir + f"/loglikes:{experiments}", loglike)

        if sampler == "nautilus":
            # Save nautilus results with comprehensive output
            import os
            import pickle

            # Create output directory if it doesn't exist
            os.makedirs(chain_dir, exist_ok=True)

            # Get additional nautilus outputs from the sampler object
            # Note: params_chain is actually the samples, loglike is the log-likelihoods
            # We need to get the actual sampler object from the nautilus call
            # The sampler object contains much more information like logZ, evidence, etc.

            # Save the complete nautilus results
            nautilus_output_file = os.path.join(
                chain_dir, f"nautilus_output_{chain_name}.pkl"
            )

            # Extract additional nautilus information from the sampler object
            nautilus_info = {}
            try:
                # Extract information from the nautilus sampler object
                nautilus_info = {
                    "evidence": sampler_naut.evidence,
                    "log_evidence": sampler_naut.log_evidence,
                    "log_evidence_err": sampler_naut.log_evidence_err,
                    "information": sampler_naut.information,
                    "parameter_names": sampler_naut.parameter_names,
                    "n_samples": sampler_naut.n_samples,
                    "n_live_points": sampler_naut.n_live_points,
                    "sampling_efficiency": sampler_naut.sampling_efficiency,
                    "n_likelihood_calls": sampler_naut.n_likelihood_calls,
                    "log_evidence_std": sampler_naut.log_evidence_std,
                }
                LOGGER.info(
                    f"Nautilus evidence: {sampler_naut.log_evidence:.4f} ± {sampler_naut.log_evidence_err:.4f}"
                )
                LOGGER.info(f"Nautilus information: {sampler_naut.information:.4f}")
                LOGGER.info(
                    f"Nautilus sampling efficiency: {sampler_naut.sampling_efficiency:.4f}"
                )
            except Exception as e:
                LOGGER.warning(f"Could not extract all nautilus information: {e}")
                # Try to get basic info
                try:
                    nautilus_info = {
                        "evidence": sampler_naut.evidence,
                        "log_evidence": sampler_naut.log_evidence,
                        "log_evidence_err": sampler_naut.log_evidence_err,
                    }
                except Exception:
                    pass

            with open(nautilus_output_file, "wb") as f:
                pickle.dump(
                    {
                        "samples": params_chain,  # Posterior samples (structured array)
                        "log_likelihoods": loglike,  # Log-likelihood values
                        "chain_name": chain_name,
                        "config": config,
                        "additional_args": additional_args,
                        "nautilus_info": nautilus_info,  # Additional nautilus-specific info
                        "parameter_names": list(params_chain.dtype.names)
                        if hasattr(params_chain, "dtype")
                        else None,
                        "n_samples": len(params_chain),
                        "log_evidence": nautilus_info.get("log_evidence", None),
                        "log_evidence_err": nautilus_info.get("log_evidence_err", None),
                        "information": nautilus_info.get("information", None),
                    },
                    f,
                )

            LOGGER.info(f"Saved complete nautilus output to {nautilus_output_file}")

            # Also save samples in numpy format for compatibility
            if chain_name is not None:
                np.save(
                    os.path.join(chain_dir, f"chains_{chain_name}_nautilus"),
                    params_chain,
                )
                np.save(
                    os.path.join(chain_dir, f"loglikes_{chain_name}_nautilus"), loglike
                )
            else:
                np.save(
                    os.path.join(chain_dir, f"chains_exps:{experiments}_nautilus"),
                    params_chain,
                )
                np.save(
                    os.path.join(chain_dir, f"loglikes:{experiments}_nautilus"), loglike
                )

        LOGGER.info("finished running MCMC")
        yield index
