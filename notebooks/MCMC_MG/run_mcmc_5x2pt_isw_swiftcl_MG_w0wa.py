#!/usr/bin/env python
"""emcee run for DESI LRG x ACT DR6 x ISW (5x2pt+ISW), MG + w0wa.

Script version of 5x2pt_isw_external_spectra_swiftcl_MG_w0wa.ipynb (MCMC part only):
    cosmopower-jax (MGCAMB emulators) -> swiftcl Limber -> bandpower binning
    -> UPanda general_lss (native ACT DR6 kaka, CMB-marginalized N0/N1) -> emcee

Data vector is a mock generated at the fiducial cosmology (optionally noisy);
covariance is the UFalcon simulation covariance (Hartlap-corrected).

Run with the `mi_framework` environment, e.g.
    python run_mcmc_5x2pt_isw_swiftcl_MG_w0wa.py --nwalkers 32 --nsteps 1200 --outdir chains/
"""
import os
import io
import sys
import time
import argparse
import contextlib

#os.environ.setdefault("JAX_PLATFORMS", "gpu")   # unset to use a GPU
#os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=1")

import numpy as np
import h5py
import emcee

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import UPanda.config as upanda_config
upanda_config.set_jax_enabled(True)
from UPanda.likelihoods.general_lss import general_lss
from UPanda.likelihoods import utils_likelihood

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_desi_swiftcl_MG as ad_swiftcl


# ----------------------------------------------------------------------------- paths
SAVED_MODELS = "/cluster/work/refregier/alexree/multiprobe_desi_act_isw/saved_models/mgcamb"
TRAINING_DATA = ("/cluster/work/refregier/alexree/multiprobe_framework/combined_probes_data/"
                 "emu_training_data_mgcamb/mgcamb_pklin_td_w0wa/total_data.h5")
NZ_DIR = ("/cluster/work/refregier/alexree/model_independent_framework/data/"
          "desi_lrg_data/redshift_distributions")
ACT_BIN = ("/cluster/work/refregier/alexree/local_packages/upanda/src/UPanda/likelihoods/"
           "data/act_dr6_lensing/binning_matrix_ACT-DR6_Clkk.txt")
BPW_FILE = ("/cluster/work/refregier/alexree/multiprobe_desi_act_isw/notebooks/"
            "set_external_spectra_example/bandpower_windows.npz")
UFALCON = ("/cluster/work/refregier/alexree/multiprobe_framework/src/multiprobe_framework/"
           "combined_probes_data/UFalcon_cls/"
           "cmb_lensing_act_cross_desi_with_auto_isw_noise=True_masking=True_"
           "num_reals=2000_apo1.0_nside2048desi_ka_corrected_binary_fixedcmb_isw.hdf5")

# ----------------------------------------------------------------------------- parameters
PARAM_NAMES = ["omega_cdm", "h", "ln10^{10}A_s", "bias_d1", "bias_d2", "bias_d3", "bias_d4",
               "w0", "wa", "sigma0", "mu0"]
PRIOR_LO = np.array([0.08, 0.55, 2.7, 0.5, 0.5, 0.5, 0.5, -2.0, -3.0, -2.0, -2.0])
PRIOR_HI = np.array([0.18, 0.80, 3.4, 3.5, 3.5, 3.5, 3.5, -0.33, 2.0, 2.0, 2.0])

FID = {"omega_cdm": 0.12, "omega_b": 0.0224, "h": 0.67, "n_s": 0.96,
       "ln10^{10}A_s": 3.044, "w0": -1.0, "wa": 0.0, "sigma0": 0.0, "mu0": 0.0}
for _i in range(1, 5):
    FID[f"bias_d{_i}"] = 1.3 + 0.15 * _i
FIXED = {"omega_b": FID["omega_b"], "n_s": FID["n_s"]}


@contextlib.contextmanager
def quiet():
    """Silence debug prints coming from imported code."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def setup(args):

    parser = argparse.ArgumentParser()

    parser.add_argument("--nwalkers", type=int, default=32)
    parser.add_argument("--nsteps", type=int, default=1200)
    parser.add_argument("--burn", type=int, default=400, help="steps discarded in the saved flat chain")
    parser.add_argument("--chunk", type=int, default=500, help="steps between progress prints")
    parser.add_argument("--outdir", default="chains")
    parser.add_argument("--tag", default="5x2pt_isw_MG_w0wa")
    parser.add_argument("--add-noise", action="store_true", help="draw a noisy mock from the sim cov")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="continue from the existing HDF5 backend")
    parser.add_argument("--vary", nargs="+", default=None, metavar="PARAM",
                        help=f"subset of parameters to sample (default: all). Choices: {PARAM_NAMES}")
    parser.add_argument("--fix", nargs="+", default=[], metavar="PARAM=VALUE",
                        help="values for non-sampled parameters (default: fiducial), e.g. --fix w0=-0.9")

    args = parser.parse_args(args)

    def _split(items):
        """Accept space- and/or comma-separated entries (esub-safe: --vary=a,b,c);
        stray quotes/brackets/spaces are stripped."""
        out = []
        for item in items:
            for tok in item.split(","):
                tok = tok.strip().strip("'\"[]() ")
                if tok:
                    out.append(tok)
        return out

    # ---- validate the sampled / fixed subsets
    if args.vary is not None:
        args.vary = _split(args.vary)
    args.fix = _split(args.fix)
    if not args.vary:
        args.vary = list(PARAM_NAMES)
    bad = [n for n in args.vary if n not in PARAM_NAMES]
    if bad:
        parser.error(f"unknown parameter(s) in --vary: {bad}. Choices: {PARAM_NAMES}")
    if len(set(args.vary)) != len(args.vary):
        parser.error("duplicate parameter(s) in --vary")
    # keep the canonical PARAM_NAMES order
    args.vary = [n for n in PARAM_NAMES if n in args.vary]

    fix_vals = {}
    for item in args.fix:
        if "=" not in item:
            parser.error(f"--fix expects PARAM=VALUE, got '{item}'")
        n, v = item.split("=", 1)
        if n not in PARAM_NAMES:
            parser.error(f"unknown parameter in --fix: '{n}'. Choices: {PARAM_NAMES}")
        if n in args.vary:
            parser.error(f"'{n}' is both sampled (--vary) and fixed (--fix)")
        fix_vals[n] = float(v)
    args.fix = fix_vals

    return args


def load_inputs():
    """k/z grids, n(z), bandpower windows, ACT binning matrix."""
    with h5py.File(TRAINING_DATA, "r") as f:
        k_emu = f["k_grid"][:]
        z_emu = f["z_grid"][:]
    z_grid, z_high = z_emu[:100], z_emu[100:]

    nz = {}
    for i in range(1, 5):
        a = np.loadtxt(f"{NZ_DIR}/nz_{i}.txt")
        a[:, 1] /= np.trapezoid(a[:, 1], a[:, 0])
        nz[i] = jnp.asarray(a)
    nz_dict = {f"dd_{i}{i}": nz[i] for i in range(1, 5)}
    nz_dict.update({f"kad_{i}": nz[i] for i in range(1, 5)})
    nz_dict.update({f"td_{i}": nz[i] for i in range(1, 5)})
    nz_dict["kat"] = nz[1]   # dummy: not used by the kat kernel

    bpw = np.load(BPW_FILE)
    bpw_dict = {k: jnp.asarray(bpw[k]) for k in bpw.files}
    act_binmat = jnp.asarray(np.loadtxt(ACT_BIN))   # (18, 3000)
    return k_emu, z_grid, z_high, nz_dict, bpw_dict, act_binmat


def main(indices, args):

    args = setup(args)

    for index in indices:

        os.makedirs(args.outdir, exist_ok=True)
        rng = np.random.default_rng(args.seed)
        print("jax", jax.__version__, "| devices:", jax.devices(), flush=True)

        # ------------------------------------------------------------------ theory
        k_emu, z_grid, z_high, nz_dict, bpw_dict, act_binmat = load_inputs()
        swiftcl_classes = ad_swiftcl.swiftcl_classes(
            [z_grid[0], z_grid[-1]], [z_grid[0], z_high[-1]], k_emu)

        def theory_blocks(params):
            """[non_kaka (1, 60) binned, kaka_unbinned (1, n_ell) from ell=2]."""
            return ad_swiftcl.compute_5x2pt_theory(
                params, swiftcl_classes, z_grid, z_high, k_emu, nz_dict, bpw_dict, act_binmat,
                native_kaka=True, model_path=SAVED_MODELS)

        # ------------------------------------------------------------------ covariance
        C = np.asarray(utils_likelihood.create_cov_lss(ad_swiftcl.SPECTRA, UFALCON, None, hartlap=True))
        assert C.shape == (78, 78)
        np.linalg.cholesky(C)   # raises if not positive-definite

        # ------------------------------------------------------------------ likelihood + mock
        with quiet():
            nk_fid, kk_fid = theory_blocks(FID)

        dtype = np.dtype([(n, "f8") for n in PARAM_NAMES])
        additional_args = dict(
            spectra=ad_swiftcl.SPECTRA,
            add_kk_official=False,
            add_ka_official=False,               # keep UFalcon sim covariance
            want_lensing_lklh_correction=True,   # ACT DR6 N0/N1 correction on kaka
            cmb_marginalized=True,
            integrated_model=True,
            indices_list=None, indices_shot=[None, None],
            indices_list_mg=None, indices_list_k_cross=None, indices_list_ka_cross=None,
            indices_list_t_cross=None, apply_t_indices=False, apply_kappa_rescaling=False,
            input_dv=np.asarray(nk_fid[0]),      # placeholder, y_obs overridden below
            mock_kaka=np.zeros(18),              # placeholder, y_obs overridden below
            input_cov=C,
        )
        lkl = general_lss(emu_model_list=[None, None], dtype=dtype, additional_args=additional_args)

        # mock data: fiducial theory pushed through general_lss (same N0/N1 + ACT binning)
        fid_pa = jnp.array([[FID[n] for n in PARAM_NAMES]])
        with quiet():
            lkl.set_external_spectra([nk_fid, kk_fid])
            y_obs = np.asarray(lkl.get_prediction(fid_pa))[0]
        if args.add_noise:
            y_obs = y_obs + np.linalg.cholesky(C) @ rng.standard_normal(len(y_obs))
        lkl.y_obs = jnp.asarray(y_obs)
        #np.save(os.path.join(args.outdir, f"datavector_{args.tag}.npy"), y_obs)
        print("likelihood ready | noise added:", args.add_noise, flush=True)

        # ------------------------------------------------------------------ sampled subset
        sample_names = args.vary
        idx_vary = np.array([PARAM_NAMES.index(n) for n in sample_names])
        # full parameter vector used for the non-sampled entries (fiducial unless --fix)
        theta_base = np.array([args.fix.get(n, FID[n]) for n in PARAM_NAMES])
        prior_lo_s, prior_hi_s = PRIOR_LO[idx_vary], PRIOR_HI[idx_vary]
        fixed_names = [n for n in PARAM_NAMES if n not in sample_names]
        print(f"sampling {len(sample_names)}/{len(PARAM_NAMES)} parameters: {sample_names}", flush=True)
        if fixed_names:
            print("fixed: " + ", ".join(f"{n}={theta_base[PARAM_NAMES.index(n)]:+.4f}"
                                        for n in fixed_names), flush=True)
        with open(os.path.join(args.outdir, f"param_names_{args.tag}.txt"), "w") as f:
            f.write("\n".join(sample_names) + "\n")

        # ------------------------------------------------------------------ posterior
        lo, hi = jnp.asarray(prior_lo_s), jnp.asarray(prior_hi_s)
        theta_base_j = jnp.asarray(theta_base)
        idx_vary_j = jnp.asarray(idx_vary)

        def _expand(thetas_sub):
            """(nw, n_vary) sampled values -> (nw, n_all) full parameter vectors."""
            full = jnp.tile(theta_base_j, (thetas_sub.shape[0], 1))
            return full.at[:, idx_vary_j].set(thetas_sub)

        def _theory_one(theta):
            p = {n: theta[i] for i, n in enumerate(PARAM_NAMES)}
            p.update(FIXED)
            nk, kk = theory_blocks(p)
            return nk[0], kk[0]

        @jax.jit
        def _log_prob(thetas_sub):
            thetas = _expand(thetas_sub)                    # (nw, n_all)
            nk_b, kk_b = jax.vmap(_theory_one)(thetas)      # (nw, 60), (nw, n_ell)
            lkl.set_external_spectra([nk_b, kk_b])
            ll = lkl.compute_like(thetas)                   # (nw,)
            inb = jnp.all((thetas_sub > lo) & (thetas_sub < hi), axis=1)
            return jnp.where(inb, ll, -jnp.inf)

        def log_prob(thetas):
            thetas = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
            return np.asarray(_log_prob(jnp.asarray(thetas)), dtype=np.float64)

        truth = np.array([FID[n] for n in sample_names])
        t0 = time.time()
        with quiet():
            log_prob(np.tile(truth, (2, 1)))   # compile (2 walkers avoids single-sample squeeze)
        print(f"compile: {time.time() - t0:.1f}s | logpost at truth: {log_prob(truth[None])[0]:.4e}",
            flush=True)

        # ------------------------------------------------------------------ emcee
        ndim = len(sample_names)
        backend = emcee.backends.HDFBackend(os.path.join(args.outdir, f"emcee_{args.tag}.h5"))
        if args.resume and backend.iteration > 0:
            if backend.shape[1] != ndim:
                raise ValueError(f"backend has ndim={backend.shape[1]} but --vary gives ndim={ndim}; "
                                 "use a different --tag or matching --vary")
            p0 = None
            print(f"resuming from iteration {backend.iteration}", flush=True)
        else:
            backend.reset(args.nwalkers, ndim)
            scale = 1e-3 * (prior_hi_s - prior_lo_s)   # prior-width jitter (non-zero for 0-valued params)
            p0 = truth[None, :] + scale[None, :] * rng.standard_normal((args.nwalkers, ndim))
            p0 = np.clip(p0, prior_lo_s + 1e-6, prior_hi_s - 1e-6)

        sampler = emcee.EnsembleSampler(args.nwalkers, ndim, log_prob, vectorize=True, backend=backend)
        state = p0 if p0 is not None else backend.get_last_sample()
        t0 = time.time()
        while backend.iteration < args.nsteps:
            n = min(args.chunk, args.nsteps - backend.iteration)
            with quiet():
                state = sampler.run_mcmc(state, n, progress=False)
            print(f"step {backend.iteration}/{args.nsteps} | {time.time() - t0:.0f}s | "
                f"acc {np.mean(sampler.acceptance_fraction):.3f}", flush=True)
        print(f"sampling: {time.time() - t0:.1f}s | mean acceptance: "
            f"{np.mean(sampler.acceptance_fraction):.3f}", flush=True)

        chain = sampler.get_chain(discard=args.burn, flat=True)
        np.save(os.path.join(args.outdir, f"chain_{args.tag}.npy"), chain)
        print("flat chain:", chain.shape)
        print("Posterior mean ± std   (truth)")
        for i, n in enumerate(sample_names):
            print(f"  {n:14s} {chain[:, i].mean():+.4f} ± {chain[:, i].std():.4f}   ({truth[i]:+.4f})")

    yield index


if __name__ == "__main__":
    main()
