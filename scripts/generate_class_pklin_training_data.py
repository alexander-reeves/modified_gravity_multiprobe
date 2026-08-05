"""
Generate CosmoPower-style P_lin training data with CLASS in pure GR + w0-wa (CPL).

This is deliberately separate from generate_mgcamb_training_data.py: no modified
gravity anywhere, no MGCAMB, standard CLASS. The only extension beyond LCDM is the
CPL dark-energy equation of state w(a) = w0 + (1 - a) wa.

Emulator layout (see configs/emulator_configs/class_w0wa/):

* inputs  — A_s_1e9, Omega_m, Omega_b, h, n_s, m_nu, w0, wa, a   (a = 1/(1+z))
* output  — P_lin(k) in (Mpc/h)^3 on a fixed 512-point log grid in h/Mpc, 1e-5 -> 1.0

`a` is a sampled *input*, not an output axis: one training row is one cosmology at one
scale factor, which is how CosmoPower models are called (once per z_eff).

The Latin-hypercube sampling and the esub main/merge structure mirror
generate_mgcamb_training_data.py so this drops into the same submission machinery.
As there, the selector-free CLI avoids esub's own --mode.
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

# Neutrino closure constant: Omega_ncdm = sum(m_nu) / (NU_MASS_FACTOR * h^2) [eV].
NU_MASS_FACTOR = 93.14


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def setup(args):
    parser = argparse.ArgumentParser(
        description="CLASS P_lin(k) training data, GR + w0wa.",
        add_help=True,
    )
    parser.add_argument("--filename_config_emu", type=str, required=True)
    parser.add_argument("--scratch", type=str, required=True)
    parser.add_argument("--n_gridpoints", type=int, required=True)
    parser.add_argument("--num_samps_per_index", type=int, required=True)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--verbosity", type=str, default="info")
    parser.add_argument(
        "--max_output_abs",
        type=float,
        default=1e30,
        help="Reject samples with any |P(k)| above this value.",
    )

    # k-grid overrides; config supplies the defaults
    parser.add_argument("--k_min", type=float, default=None)
    parser.add_argument("--k_max", type=float, default=None)
    parser.add_argument("--n_k", type=int, default=None)

    args = parser.parse_args(args)

    config_emu = utils.load_config(args.filename_config_emu)
    parameters = config_emu["parameters"]
    class_fixed = config_emu.get("class_fixed", {}) or {}
    constraints = config_emu.get("constraints", []) or []

    distributions = [p["distribution"] for p in parameters]
    prior_ranges = []
    for param in parameters:
        dist = param["distribution"]
        if dist == "flat":
            prior_ranges.append((param["min"], param["max"]))
        elif dist == "gaussian":
            kw = param.get("distribution_kwargs", {}) or {}
            mu, cov = kw.get("mu"), kw.get("cov")
            if mu is None or cov is None:
                raise ValueError(
                    f"Gaussian prior for {param['name']} needs mu & cov in "
                    "distribution_kwargs."
                )
            prior_ranges.append((mu, np.sqrt(cov)))
        else:
            raise ValueError(f"Unknown distribution type: {dist}")

    k_grid = _build_k_grid(args, config_emu)

    logger.set_logger_level(LOGGER, str(args.verbosity))
    LOGGER.debug("CLI args: %s", args)

    os.makedirs(args.scratch, exist_ok=True)

    return {
        "args": args,
        "parameters": parameters,
        "prior_ranges": prior_ranges,
        "distributions": distributions,
        "class_fixed": class_fixed,
        "constraints": constraints,
        "k_grid": k_grid,
    }


def _build_k_grid(args, config_emu):
    """Fixed CosmoPower-style k grid in h/Mpc; this is the emulator's `modes`."""
    cfg = config_emu.get("k_grid", {}) or {}
    k_min = args.k_min if args.k_min is not None else cfg.get("k_min", 1e-5)
    k_max = args.k_max if args.k_max is not None else cfg.get("k_max", 1.0)
    n_k = args.n_k if args.n_k is not None else cfg.get("n_k", 512)
    units = cfg.get("units", "h_Mpc-1")
    if units != "h_Mpc-1":
        raise ValueError(
            f"This emulator is defined on a h/Mpc k-grid; got units={units!r}."
        )
    if k_min <= 0:
        raise ValueError("Log k spacing requires k_min > 0.")
    return {"k": np.logspace(np.log10(k_min), np.log10(k_max), n_k), "units": units}


def _passes_constraints(theta_dict, constraints):
    """Physical prior cuts applied before CLASS runs (e.g. "w0 + wa < 0")."""
    for expr in constraints:
        if not eval(expr, {"__builtins__": {}}, theta_dict):  # noqa: S307 - in-repo configs
            return False, expr
    return True, None


# ---------------------------------------------------------------------------
# CLASS call
# ---------------------------------------------------------------------------
def _build_class_params(theta_dict, class_fixed):
    """Map the sampled emulator inputs onto CLASS input keys.

    Omega_m is the TOTAL matter fraction today, so the CDM component is
    Omega_cdm = Omega_m - Omega_b - Omega_ncdm, with the massive-neutrino fraction
    closed by Omega_ncdm = m_nu / (93.14 h^2).
    """
    h = float(theta_dict["h"])
    m_nu = float(theta_dict["m_nu"])
    omega_m = float(theta_dict["Omega_m"])
    omega_b = float(theta_dict["Omega_b"])

    omega_ncdm = m_nu / (NU_MASS_FACTOR * h**2)
    omega_cdm = omega_m - omega_b - omega_ncdm
    if omega_cdm <= 0:
        raise ValueError(
            f"Omega_cdm = {omega_cdm:.4g} <= 0 "
            f"(Omega_m={omega_m:.4g}, Omega_b={omega_b:.4g}, Omega_ncdm={omega_ncdm:.4g})"
        )

    z = 1.0 / float(theta_dict["a"]) - 1.0

    params = dict(class_fixed)
    params.update(
        {
            "h": h,
            "Omega_b": omega_b,
            "Omega_cdm": omega_cdm,
            "A_s": float(theta_dict["A_s_1e9"]) * 1e-9,
            "n_s": float(theta_dict["n_s"]),
            "w0_fld": float(theta_dict["w0"]),
            "wa_fld": float(theta_dict["wa"]),
            # z_max_pk must cover the requested redshift with a little headroom
            "z_max_pk": max(z * 1.05, 0.1),
        }
    )

    if m_nu > 0:
        params["m_ncdm"] = m_nu / params.get("deg_ncdm", 3)  # per-species mass
        params["N_ur"] = 0.00441  # 3 degenerate massive species
    else:
        # Massless limit: drop the ncdm sector entirely rather than feed CLASS m=0
        for key in ("N_ncdm", "deg_ncdm", "T_ncdm", "m_ncdm"):
            params.pop(key, None)
        params["N_ur"] = 3.044

    return params, z


def _compute_pklin(theta_dict, class_fixed, k_grid):
    """P_lin(k) in (Mpc/h)^3 on the h/Mpc grid, at the sampled scale factor."""
    from classy import Class

    params, z = _build_class_params(theta_dict, class_fixed)
    h = params["h"]

    cosmo = Class()
    try:
        cosmo.set(params)
        cosmo.compute()
        # classy wants k in 1/Mpc and returns Mpc^3; convert both ends to h units.
        k_mpc = k_grid["k"] * h
        pk_mpc3 = np.array([cosmo.pk_lin(float(kk), z) for kk in k_mpc])
        return pk_mpc3 * h**3
    finally:
        # Without these classy leaks a few MB per call, which matters over
        # thousands of samples in one job.
        cosmo.struct_cleanup()
        cosmo.empty()


def _validate_output(out, args):
    arr = np.asarray(out)
    if not np.all(np.isfinite(arr)):
        return False, "non-finite values"
    if np.any(arr <= 0):
        return False, "non-positive P(k)"
    if np.any(np.abs(arr) > args.max_output_abs):
        return False, f"|P(k)| > {args.max_output_abs:g}"
    return True, None


# ---------------------------------------------------------------------------
# Main / merge (esub entry points)
# ---------------------------------------------------------------------------
def main(indices, args):
    state = setup(args)
    args_ns = state["args"]
    parameters = state["parameters"]
    class_fixed = state["class_fixed"]
    constraints = state["constraints"]
    k_grid = state["k_grid"]

    # Seed passed explicitly: scipy's QMC engines carry their own Generator, so
    # np.random.seed() does not reach them and every job would otherwise draw a
    # different hypercube and slice it.
    np.random.seed(42)
    lhd = qmc.LatinHypercube(d=len(parameters), seed=42).random(n=args_ns.n_gridpoints)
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
                    desc=f"Index {index} (class_pklin)",
                    unit="sample")
        for j in pbar:
            params = sub_samples[j]
            theta_dict = {p["name"]: params[i] for i, p in enumerate(parameters)}
            passes, violated = _passes_constraints(theta_dict, constraints)
            if not passes:
                LOGGER.debug("Rejected sample %d (job %d): violates %s",
                             j, index, violated)
                skipped.append(j)
                pbar.set_postfix({"ok": len(outputs_array),
                                  "fail": len(bad), "skip": len(skipped)})
                continue
            try:
                out = _compute_pklin(theta_dict, class_fixed, k_grid)
                valid, reason = _validate_output(out, args_ns)
                if not valid:
                    LOGGER.warning("Skipped sample %d (job %d): %s | params=%s",
                                   j, index, reason, theta_dict)
                    skipped.append(j)
                    pbar.set_postfix({"ok": len(outputs_array),
                                      "fail": len(bad), "skip": len(skipped)})
                    continue
                outputs_array.append(out)
                params_array.append(params)
                pbar.set_postfix({"ok": len(outputs_array),
                                  "fail": len(bad), "skip": len(skipped)})
            except Exception as e:
                LOGGER.warning("Failed sample %d (job %d): %s | params=%s",
                               j, index, e, theta_dict)
                bad.append(j)
                pbar.set_postfix({"ok": len(outputs_array),
                                  "fail": len(bad), "skip": len(skipped)})

        LOGGER.info("Index %d: ok=%d fail=%d skip=%d",
                    index, len(outputs_array), len(bad), len(skipped))

        outputs_array = np.array(outputs_array)
        dtype = [(p["name"], float) for p in parameters]
        params_array = np.array([tuple(row) for row in params_array], dtype=dtype)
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
        h5.attrs["output_mode"] = "pklin_gr_w0wa"
        h5.attrs["boltzmann"] = "class"
        h5.attrs["gravity"] = "GR"
        h5.attrs["dark_energy"] = "CPL w(a) = w0 + (1-a) wa"
        h5.attrs["pk_units"] = "(Mpc/h)^3"
        h5.attrs["k_units"] = "h/Mpc"
        if "k_grid" in h5:
            del h5["k_grid"]
        h5.create_dataset("k_grid", data=np.asarray(k_grid["k"]))

        for index in indices:
            path = os.path.join(args_ns.scratch, f"data_{index}.npz")
            if not os.path.exists(path):
                LOGGER.warning("Missing %s, skipping", path)
                continue
            with np.load(path, allow_pickle=True) as npz:
                if npz["cls"].shape[0] == 0:
                    LOGGER.warning("Empty %s, skipping", path)
                    continue
                for name in DATASETS:
                    arr = npz[name]
                    if name not in dsets:
                        dsets[name] = _require_once(h5, name, arr)
                    buffers[name].append(arr)
                total_rows += npz["cls"].shape[0]
            for name in DATASETS:
                if sum(b.shape[0] for b in buffers[name]) >= buffer_rows:
                    _flush(name)

        for name in DATASETS:
            _flush(name)

    LOGGER.info("Merged %d samples into %s", total_rows, h5_path)


if __name__ == "__main__":
    import sys

    list(main([0], sys.argv[1:]))
