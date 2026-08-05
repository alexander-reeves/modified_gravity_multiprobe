"""
Generate emulator training data using MGCAMB (https://github.com/sfu-cosmo/MGCAMB).

Three output modes selectable via --output_mode:

* cmb   — lensed scalar CMB Cls (TT, EE, TE, BB) up to --ellmax
* hz    — H(z) on a user-supplied z-grid
* pklin — linear matter power spectrum P_lin(k, z) on a user-supplied (k, z) grid
          (default: COSMOPOWER baseline — k log-spaced 420 modes ∈ [1e-5, 10] Mpc^-1,
           z linear 100 points ∈ [0, 5]; Spurio Mancini et al. 2022)

The Latin-hypercube sampling, esub main/merge structure, and HDF5 merge logic
mirror scripts/generate_emulator_training_data.py. MGCAMB is assumed to be
installed in the active venv: this script `import camb` and uses
`pars.set_mgparams(...)` for the MG-specific knobs.

The script's selector flag is named --output_mode (NOT --mode) to avoid
colliding with esub's own --mode=jobarray.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from collections import defaultdict

import h5py
import numpy as np
from tqdm.auto import tqdm

mp.set_start_method("fork", force=True)


def set_omp_threads(fallback: int = 4) -> None:
    """Set OMP_NUM_THREADS from Slurm before any heavy imports."""
    threads = os.getenv("SLURM_CPUS_PER_TASK")
    if threads is None:
        threads = (
            os.getenv("SLURM_CPUS_ON_NODE")
            or os.getenv("SLURM_JOB_CPUS_PER_NODE")
            or os.getenv("SLURM_NPROCS")
        )
    if threads is None:
        threads = str(min(fallback, mp.cpu_count()))
    os.environ["OMP_NUM_THREADS"] = str(int(threads))


set_omp_threads()
print("OMP_NUM_THREADS =", os.environ["OMP_NUM_THREADS"])

from cosmic_toolbox import logger  # noqa: E402
from scipy.stats import qmc  # noqa: E402

from multiprobe_framework import emulator, utils  # noqa: E402

LOGGER = logger.get_logger(__name__)

VALID_MODES = ("cmb", "hz", "pklin", "chiz", "daz")
CMB_COMPONENTS = ("TT", "EE", "BB", "TE")


def setup(args):
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output_mode",
        type=str,
        required=True,
        choices=VALID_MODES,
        help="Which emulator training quantity to generate.",
    )
    parser.add_argument("--num_samps_per_index", type=int, required=True)
    parser.add_argument(
        "--n_gridpoints",
        type=int,
        required=True,
        help="Total LHC points; should equal n_jobs * num_samps_per_index.",
    )
    parser.add_argument(
        "--lhc_seed",
        type=int,
        default=42,
        help="Seed for the Latin hypercube. MUST be changed for a top-up run: with the "
             "same seed and the same prior box the LHC redraws the *same* points, so a "
             "top-up that only tightens `constraints` would return a subset of the "
             "existing samples rather than new ones. Default 42 reproduces the original "
             "runs.",
    )
    parser.add_argument(
        "--filename_config_emu",
        type=str,
        required=True,
        help="Emulator config (sampled parameters + priors + MG block + grids).",
    )
    parser.add_argument("--scratch", type=str, required=True)
    parser.add_argument("--verbosity", default="warning", type=str)

    # CMB-only
    parser.add_argument("--ellmax", type=int, default=5500)
    parser.add_argument("--high_prec", action="store_true")
    parser.add_argument(
        "--max_output_abs",
        type=float,
        default=1.0e20,
        help="Reject samples with any |output| above this value.",
    )
    parser.add_argument(
        "--cmb_ell_min_quality",
        type=int,
        default=2,
        help="Start ell for CMB quality checks; ell=0,1 are zero by convention.",
    )

    # H(z) and pklin grids — CLI overrides config
    parser.add_argument("--z_min", type=float, default=None)
    parser.add_argument("--z_max", type=float, default=None)
    parser.add_argument("--n_z", type=int, default=None)
    parser.add_argument("--z_spacing", type=str, default=None,
                        choices=["linear", "log"])
    parser.add_argument("--z_cmb", type=float, default=None,
                        help="Recombination redshift; end of the high-z extension.")
    parser.add_argument("--n_z_cmb", type=int, default=None,
                        help="Number of log-spaced points appended between z_max and z_cmb.")

    # pklin-only
    parser.add_argument("--k_min", type=float, default=None)
    parser.add_argument("--k_max", type=float, default=None)
    parser.add_argument("--n_k", type=int, default=None)
    parser.add_argument("--k_spacing", type=str, default=None,
                        choices=["linear", "log"])
    parser.add_argument("--k_units", type=str, default=None,
                        choices=["Mpc-1", "h_Mpc-1"])

    args = parser.parse_args(args)

    config_emu = utils.load_config(args.filename_config_emu)
    parameters = config_emu["parameters"]
    mg_fixed = config_emu.get("mg_fixed", {}) or {}
    constraints = config_emu.get("constraints", []) or []

    distributions = [p["distribution"] for p in parameters]
    prior_ranges = []
    for param in parameters:
        dist = param["distribution"]
        if dist == "flat":
            prior_ranges.append((param["min"], param["max"]))
        elif dist == "gaussian":
            kw = param.get("distribution_kwargs", {}) or {}
            mu = kw.get("mu")
            cov = kw.get("cov")
            if mu is None or cov is None:
                raise ValueError(
                    f"Gaussian prior for {param['name']} needs mu & cov in "
                    "distribution_kwargs."
                )
            prior_ranges.append((mu, np.sqrt(cov)))
        else:
            raise ValueError(f"Unknown distribution type: {dist}")

    z_grid = _build_z_grid(args, config_emu)
    k_grid = _build_k_grid(args, config_emu) if args.output_mode == "pklin" else None

    logger.set_logger_level(LOGGER, str(args.verbosity))
    LOGGER.debug("CLI args: %s", args)

    os.makedirs(args.scratch, exist_ok=True)

    return {
        "args": args,
        "parameters": parameters,
        "prior_ranges": prior_ranges,
        "distributions": distributions,
        "mg_fixed": mg_fixed,
        "constraints": constraints,
        "z_grid": z_grid,
        "k_grid": k_grid,
    }


def _passes_constraints(theta_dict, constraints):
    """Physical prior cuts applied before any CAMB call.

    Each constraint is an expression over the sampled parameter names, e.g.
    "w0 + wa < 0" to drop early-DE / recollapsing CPL models. Rejecting these up
    front is much cheaper than letting CAMB raise on them one sample at a time.
    """
    for expr in constraints:
        if not eval(expr, {"__builtins__": {}}, theta_dict):  # noqa: S307 - in-repo configs
            return False, expr
    return True, None


def _build_z_grid(args, config_emu):
    """Build a 1D z-array from CLI flags falling back to config defaults.

    If `z_cmb` / `n_z_cmb` are set, `n_z_cmb` log-spaced points are appended above
    the base grid, running from just past z_max out to the recombination redshift
    z_cmb, so the emulators cover the whole line of sight back to the CMB.
    """
    if args.output_mode == "cmb":
        return None
    cfg = config_emu.get("z_grid", {}) or {}
    z_min = args.z_min if args.z_min is not None else cfg.get("z_min", 0.0)
    z_max = args.z_max if args.z_max is not None else cfg.get("z_max", 5.0)
    n_z = args.n_z if args.n_z is not None else cfg.get("n_z", 100)
    spacing = args.z_spacing if args.z_spacing is not None else cfg.get("spacing", "linear")
    if spacing == "log":
        if z_min <= 0:
            raise ValueError("Log z_spacing requires z_min > 0.")
        z = np.logspace(np.log10(z_min), np.log10(z_max), n_z)
    else:
        z = np.linspace(z_min, z_max, n_z)

    z_cmb = args.z_cmb if args.z_cmb is not None else cfg.get("z_cmb")
    n_z_cmb = args.n_z_cmb if args.n_z_cmb is not None else cfg.get("n_z_cmb", 0)
    if z_cmb is not None and n_z_cmb:
        if z_max <= 0:
            raise ValueError("The high-z extension requires z_max > 0.")
        if z_cmb <= z_max:
            raise ValueError(f"z_cmb ({z_cmb}) must be above z_max ({z_max}).")
        # The first logspace point repeats z_max, so drop it: exactly n_z_cmb
        # points are *added*, the last one landing on z_cmb.
        z_high = np.logspace(np.log10(z_max), np.log10(z_cmb), n_z_cmb + 1)[1:]
        z = np.concatenate([z, z_high])
    return z


def _build_k_grid(args, config_emu):
    """Build a 1D k-array; returns dict with array + units."""
    cfg = config_emu.get("k_grid", {}) or {}
    k_min = args.k_min if args.k_min is not None else cfg.get("k_min", 1e-5)
    k_max = args.k_max if args.k_max is not None else cfg.get("k_max", 10.0)
    n_k = args.n_k if args.n_k is not None else cfg.get("n_k", 420)
    spacing = args.k_spacing if args.k_spacing is not None else cfg.get("spacing", "log")
    units = args.k_units if args.k_units is not None else cfg.get("units", "Mpc-1")
    if spacing == "log":
        if k_min <= 0:
            raise ValueError("Log k_spacing requires k_min > 0.")
        k = np.logspace(np.log10(k_min), np.log10(k_max), n_k)
    else:
        k = np.linspace(k_min, k_max, n_k)
    return {"k": k, "units": units}


# ---------------------------------------------------------------------------
# Per-mode CAMB calls
# ---------------------------------------------------------------------------
def _split_theta(theta_dict, parameters):
    """Route sampled values into cosmology / initpower / mg keyword dicts."""
    cosmo_kwargs, init_kwargs, mg_kwargs = {}, {}, {}
    for p in parameters:
        target = p.get("target", "cosmology")
        camb_name = p.get("camb_name", p["name"])
        value = theta_dict[p["name"]]
        if target == "cosmology":
            cosmo_kwargs[camb_name] = value
        elif target == "initpower":
            init_kwargs[camb_name] = value
        elif target == "mg":
            mg_kwargs[camb_name] = value
        else:
            raise ValueError(f"Unknown target {target!r} for {p['name']}")
    # h is sampled but CAMB wants H0 in km/s/Mpc
    if "H0" in cosmo_kwargs and cosmo_kwargs["H0"] < 5:
        cosmo_kwargs["H0"] = 100.0 * cosmo_kwargs["H0"]
    # ln10As → As
    if "ln10As" in init_kwargs:
        init_kwargs["As"] = 1e-10 * np.exp(init_kwargs.pop("ln10As"))
    return cosmo_kwargs, init_kwargs, mg_kwargs


def _build_camb_pars(theta_dict, parameters, mg_fixed):
    import camb

    cosmo_kwargs, init_kwargs, mg_kwargs = _split_theta(theta_dict, parameters)
    pars = camb.CAMBparams()
    pars.set_cosmology(**cosmo_kwargs)
    pars.InitPower.set_params(**init_kwargs)
    if mg_fixed or mg_kwargs:
        pars.set_mgparams(**{**mg_fixed, **mg_kwargs})
    return pars, camb


def _compute_cmb(pars, camb_mod, args):
    pars.set_for_lmax(args.ellmax, lens_potential_accuracy=1)
    if args.high_prec:
        pars.set_accuracy(AccuracyBoost=2.0, lSampleBoost=2.0, lAccuracyBoost=2.0)
    results = camb_mod.get_results(pars)
    cls = results.get_lensed_scalar_cls(CMB_unit="muK")  # (lmax+1, 4): TT,EE,BB,TE
    return cls.flatten()


# H(z), chi(z) and D_A(z) are pure background quantities, so these use
# get_background rather than get_results: get_results additionally solves the whole
# perturbation hierarchy, which for these outputs is both wasted work and a liability.
# Verified identical to get_results to 0 ulp on H/chi/D_A, ~100x faster (21.9 s -> 0.22 s),
# and it still returns cleanly at MG points where the perturbation solver hits
# "Dverk error -3" (mu*gamma < 0). That last part matters for emulator_config_hz.yaml,
# which samples mu0/sigma0 for parameter-vector parity even though H(z) cannot depend
# on them -- under get_results those samples were failing at ~50%.
def _compute_hz(pars, camb_mod, z_grid):
    results = camb_mod.get_background(pars)
    return np.asarray(results.hubble_parameter(z_grid))


def _compute_chiz(pars, camb_mod, z_grid):
    results = camb_mod.get_background(pars)
    return np.asarray(results.comoving_radial_distance(z_grid))  # Mpc


def _compute_daz(pars, camb_mod, z_grid):
    results = camb_mod.get_background(pars)
    return np.asarray(results.angular_diameter_distance(z_grid))  # Mpc, D_A = chi/(1+z)


def _compute_pklin(pars, camb_mod, z_grid, k_grid):
    hubble_units = (k_grid["units"] == "h_Mpc-1")
    pk_interp = camb_mod.get_matter_power_interpolator(
        pars,
        nonlinear=False,
        hubble_units=hubble_units,
        k_hunit=hubble_units,
        kmax=float(k_grid["k"].max()) * 1.05,
        zmax=float(np.asarray(z_grid).max()) + 0.1,
    )
    pk = pk_interp.P(z_grid, k_grid["k"])  # shape (n_z, n_k)
    return np.asarray(pk).flatten()


def _validate_output(out, output_mode, args):
    """Reject numerically unstable but finite CAMB outputs before saving."""
    arr = np.asarray(out)
    if not np.all(np.isfinite(arr)):
        return False, "non-finite values"
    if np.any(np.abs(arr) > args.max_output_abs):
        return False, f"|output| > {args.max_output_abs:g}"

    if output_mode == "cmb":
        n_components = len(CMB_COMPONENTS)
        if arr.size % n_components != 0:
            return False, f"CMB output length {arr.size} is not divisible by {n_components}"
        cls = arr.reshape(arr.size // n_components, n_components)
        ell_min = max(args.cmb_ell_min_quality, 0)
        checked = cls[ell_min:]
        if checked.size == 0:
            return False, "empty CMB quality-check range"
        # TT/EE/BB should be non-negative. TE is signed and is not checked here.
        if np.any(checked[:, :3] < 0):
            return False, "negative TT/EE/BB CMB power"
        if np.any(checked[:, :3] == 0):
            return False, "zero TT/EE/BB CMB power"
    elif output_mode in {"hz", "chiz", "daz", "pklin"}:
        if np.any(arr < 0):
            return False, "negative output"

    return True, None


# ---------------------------------------------------------------------------
# Main / merge (esub entry points)
# ---------------------------------------------------------------------------
def main(indices, args):
    state = setup(args)
    args_ns = state["args"]
    parameters = state["parameters"]
    mg_fixed = state["mg_fixed"]
    constraints = state["constraints"]
    z_grid = state["z_grid"]
    k_grid = state["k_grid"]

    # The seed must be passed explicitly: as of scipy 1.7 QMCEngine uses its own
    # Generator, so np.random.seed() does NOT reach it. Without this every esub job
    # draws a *different* hypercube and slices it, so the union of the per-job slices
    # is not the intended Latin hypercube (and the run is not reproducible).
    np.random.seed(args_ns.lhc_seed)
    lhd = qmc.LatinHypercube(
        d=len(parameters), seed=args_ns.lhc_seed
    ).random(n=args_ns.n_gridpoints)
    sampled_values = emulator.sample_from_hypercube(
        lhd, state["prior_ranges"], distributions=state["distributions"]
    )

    for index in indices:
        start = index * args_ns.num_samps_per_index
        end = start + args_ns.num_samps_per_index
        sub_samples = sampled_values[start:end]

        outputs_array, params_array = [], []
        bad, skipped = [], []

        pbar = tqdm(range(sub_samples.shape[0]),
                    desc=f"Index {index} ({args_ns.output_mode})",
                    unit="sample")
        for j in pbar:
            params = sub_samples[j]
            theta_dict = {p["name"]: params[i] for i, p in enumerate(parameters)}
            passes, violated = _passes_constraints(theta_dict, constraints)
            if not passes:
                LOGGER.debug("Rejected sample %d (job %d): violates %s | params=%s",
                             j, index, violated, theta_dict)
                skipped.append(j)
                pbar.set_postfix({"ok": len(outputs_array),
                                  "fail": len(bad), "skip": len(skipped)})
                continue
            try:
                pars, camb_mod = _build_camb_pars(theta_dict, parameters, mg_fixed)
                if args_ns.output_mode == "cmb":
                    out = _compute_cmb(pars, camb_mod, args_ns)
                elif args_ns.output_mode == "hz":
                    out = _compute_hz(pars, camb_mod, z_grid)
                elif args_ns.output_mode == "chiz":
                    out = _compute_chiz(pars, camb_mod, z_grid)
                elif args_ns.output_mode == "daz":
                    out = _compute_daz(pars, camb_mod, z_grid)
                elif args_ns.output_mode == "pklin":
                    out = _compute_pklin(pars, camb_mod, z_grid, k_grid)
                else:
                    raise ValueError(f"Unknown output_mode {args_ns.output_mode}")
                valid, reason = _validate_output(out, args_ns.output_mode, args_ns)
                if not valid:
                    LOGGER.warning(
                        "Skipped sample %d (job %d): %s | params=%s",
                        j, index, reason, theta_dict,
                    )
                    skipped.append(j)
                    pbar.set_postfix({"ok": len(outputs_array),
                                      "fail": len(bad), "skip": len(skipped)})
                    continue
                outputs_array.append(out)
                params_array.append(params)
                pbar.set_postfix({"ok": len(outputs_array),
                                  "fail": len(bad), "skip": len(skipped)})
            except Exception as e:
                LOGGER.warning(
                    "Failed sample %d (job %d): %s | params=%s",
                    j, index, e, theta_dict,
                )
                bad.append(j)
                pbar.set_postfix({"ok": len(outputs_array),
                                  "fail": len(bad), "skip": len(skipped)})

        LOGGER.info("Index %d: ok=%d fail=%d skip=%d",
                    index, len(outputs_array), len(bad), len(skipped))

        outputs_array = np.array(outputs_array)
        dtype = [(p["name"], float) for p in parameters]
        params_array = np.array(
            [tuple(row) for row in params_array],
            dtype=dtype,
        )
        np.savez(
            os.path.join(args_ns.scratch, f"data_{index}.npz"),
            cls=outputs_array,
            params=params_array,
        )
        yield index


def merge(indices, args, *, buffer_rows: int = 1_000) -> None:
    """Collect per-job .npz files into a single HDF5 file."""
    state = setup(args)
    args_ns = state["args"]
    z_grid = state["z_grid"]
    k_grid = state["k_grid"]

    DATASETS = ["cls", "params"]
    true_shape: dict[str, tuple] = {}
    true_dtype: dict[str, np.dtype] = {}
    buffers: dict[str, list] = defaultdict(list)
    offsets: dict[str, int] = defaultdict(int)
    dsets: dict[str, h5py.Dataset] = {}

    TARGET_CHUNK_KB = 3000
    from hdf5plugin import Zstd
    CODEC = Zstd(clevel=2)

    def _require_once(h5, name, sample):
        rows, *rest = sample.shape
        true_shape[name] = tuple(rest)
        true_dtype[name] = sample.dtype
        row_bytes = sample.dtype.itemsize * (np.prod(rest) or 1)
        chunk_rows = max(1, (TARGET_CHUNK_KB * 1024) // row_bytes)
        return h5.require_dataset(
            name,
            shape=(0, *rest),
            maxshape=(None, *rest),
            chunks=(chunk_rows, *rest),
            dtype=sample.dtype,
            **CODEC,
        )

    def _flush(name):
        if not buffers[name]:
            return
        data = np.concatenate(buffers[name], axis=0)
        dset = dsets[name]
        n_rows = data.shape[0]
        new_size = offsets[name] + n_rows
        dset.resize((new_size, *true_shape[name]))
        dset[offsets[name]:new_size, ...] = data
        offsets[name] += n_rows
        buffers[name].clear()

    h5_path = os.path.join(args_ns.scratch, "total_data.h5")
    total_rows = 0
    with h5py.File(h5_path, "a", libver="latest") as h5:
        # Metadata attrs for downstream code to identify the mode and grids.
        # HDF5 datasets are named "cls" (outputs) and "params" to match
        # the train_emulator.py expected format (f["cls"] / f["params"]).
        h5.attrs["output_mode"] = args_ns.output_mode
        if args_ns.output_mode == "cmb":
            h5.attrs["ellmax"] = args_ns.ellmax
            h5.attrs["cl_components"] = np.array(["TT", "EE", "BB", "TE"], dtype="S")
        if args_ns.output_mode == "chiz":
            h5.attrs["chi_units"] = "Mpc"
        if args_ns.output_mode == "daz":
            h5.attrs["da_units"] = "Mpc"
        if z_grid is not None:
            if "z_grid" in h5:
                del h5["z_grid"]
            h5.create_dataset("z_grid", data=np.asarray(z_grid))
        if k_grid is not None:
            if "k_grid" in h5:
                del h5["k_grid"]
            kdset = h5.create_dataset("k_grid", data=np.asarray(k_grid["k"]))
            kdset.attrs["units"] = k_grid["units"]

        for idx in tqdm(indices, desc="merge"):
            npz_path = os.path.join(args_ns.scratch, f"data_{idx}.npz")
            try:
                with np.load(npz_path, mmap_mode="r") as z:
                    if not dsets:
                        for name in DATASETS:
                            dsets[name] = _require_once(h5, name, z[name])
                    skip = False
                    for name in DATASETS:
                        if (z[name].shape[1:] != true_shape[name]
                                or z[name].dtype != true_dtype[name]):
                            LOGGER.warning(
                                "Skip %s: %s shape %s, dtype %s; expected (*,%s) %s",
                                npz_path, name, z[name].shape, z[name].dtype,
                                true_shape[name], true_dtype[name],
                            )
                            skip = True
                            break
                    if skip:
                        continue
                    for name in DATASETS:
                        buffers[name].append(z[name].copy())
                        if sum(b.shape[0] for b in buffers[name]) >= buffer_rows:
                            _flush(name)
                    total_rows += z["cls"].shape[0]
            except Exception as e:
                LOGGER.warning("Could not load %s: %s", npz_path, e)

        for name in DATASETS:
            _flush(name)

    LOGGER.info("Merge complete → %s", h5_path)
    LOGGER.info("Total training rows: %d", total_rows)
