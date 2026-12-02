"""
- This script tests the Gaussianity of the simulated pseudo-Cl's across the ell-range. It takes as input the HDF5
database produced by compute_map_pseudo_cls.py (one dataset per spectrum, of shape (num_reals, n_bin)).
- For each spectrum and each bandpower it computes:
    * the sample skewness and excess kurtosis (with their Gaussian standard errors sqrt(6/n), sqrt(24/n)),
    * p-values of the D'Agostino skewness, kurtosis and K^2 omnibus tests, and of the Shapiro-Wilk test,
    * the fraction of realisations beyond +-3 sigma (expected 0.0027 for a Gaussian).
  For each spectrum as a whole (multivariate test, on the bins inside the analysis ell-range when available):
    * Mardia's multivariate skewness and kurtosis tests,
    * a KS test of the in-sample Mahalanobis distances against their exact distribution under Gaussianity,
      (n-1)^2/n * Beta(p/2, (n-p-1)/2).
- The merge step additionally performs the multivariate tests on the full concatenated data vector (all spectra),
applies a Bonferroni and Benjamini-Hochberg correction across all bandpowers, and produces summary plots.
- The code is parallelized such that each job index handles one spectrum.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from cosmic_toolbox import logger
from scipy import stats

from multiprobe_framework import utils

LOGGER = logger.get_logger(__name__)


def setup(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cls_database",
        type=str,
        required=True,
        help="The HDF5 file containing the Cl realisations (output of compute_map_pseudo_cls.py)",
    )
    parser.add_argument(
        "--spectra_subset",
        type=str,
        default=None,
        help="The subset of spectra (from the config) to test. If not set, all spectra in the database are tested",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_fiducial.yaml",
        help="The configuration file used to get the analysis ell-ranges",
    )
    parser.add_argument(
        "--verbosity",
        default="warning",
        type=str,
        action="store",
        help="Verbosity level",
    )
    parser.add_argument(
        "--scratch",
        type=str,
        required=True,
        help="The scratch directory to store the intermediate files",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="The name of the output, defaults to the stem of the cls database",
    )
    parser.add_argument(
        "--path_wsp",
        type=str,
        default=None,
        help="The path to the NaMaster workspaces, used to compute the effective ell of each bandpower",
    )
    parser.add_argument(
        "--max_reals",
        type=int,
        default=None,
        help="Only use the first max_reals realisations (e.g. to only use independent signal realisations)",
    )
    parser.add_argument(
        "--include_bmodes",
        action="store_true",
        help="Whether to also test the *_bb datasets if present in the database",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level used to flag non-Gaussian bandpowers",
    )

    args = parser.parse_args(args)

    # set up logger and print args
    logger.set_logger_level(LOGGER, str(args.verbosity))
    LOGGER.debug(
        "######################## Read in command "
        "line arguments as ############################"
    )
    LOGGER.debug(args)
    LOGGER.debug("####################################################")

    path_config = (
        args.config
        if Path(args.config).is_absolute()
        else utils.rel2realpath(f"../../configs/pipeline_configs/{args.config}")
    )
    config_loaded = utils.load_config(path_config)
    setup_dict = config_loaded["analysis_setup"]

    with h5py.File(args.cls_database, mode="r") as f:
        available = list(f.keys())

    if args.spectra_subset is not None:
        requested = [sp for sp in setup_dict[args.spectra_subset]]
        if args.include_bmodes:
            requested += [f"{sp}_bb" for sp in requested]
        missing = [sp for sp in requested if sp not in available]
        if len(missing) > 0:
            LOGGER.warning(f"Spectra not found in the database, skipped: {missing}")
        spectra = [sp for sp in requested if sp in available]
    else:
        spectra = [
            sp for sp in available if args.include_bmodes or not sp.endswith("_bb")
        ]
    # sort so that the mapping index -> spectrum is deterministic across jobs
    spectra = sorted(spectra)
    LOGGER.info(f"{len(spectra)} spectra to be tested: {spectra}")

    data_dir = utils.rel2realpath("../../combined_probes_data")
    name = args.name if args.name is not None else Path(args.cls_database).stem

    path_output = data_dir + "/gaussianity_tests/"
    Path(path_output).mkdir(parents=True, exist_ok=True)
    output_fn = path_output + f"/gaussianity_{name}.hdf5"
    plot_fn = path_output + f"/gaussianity_{name}.pdf"
    summary_fn = path_output + f"/gaussianity_{name}_summary.txt"

    scratch_directory = args.scratch + f"/gaussianity_{name}"
    Path(scratch_directory).mkdir(parents=True, exist_ok=True)

    return (
        setup_dict,
        spectra,
        data_dir,
        scratch_directory,
        output_fn,
        plot_fn,
        summary_fn,
        args,
    )


# --------------------------------------------------------------------------------------
# helper functions
# --------------------------------------------------------------------------------------


def load_realisations(f, spec, max_reals=None):
    """
    Load the realisations of a spectrum from the database and return them together with
    the indices of the valid (non-zero, finite) realisations.
    """
    cls = np.asarray(f[spec][:], dtype=np.float64)
    if max_reals is not None:
        cls = cls[:max_reals]
    valid = np.all(np.isfinite(cls), axis=1) & ~np.all(cls == 0, axis=1)
    return cls, valid


def get_effective_ells(spec, n_bin, path_wsp, data_dir):
    """
    Return the effective ell of each bandpower. Uses the official binning matrices for kk and kaka,
    and the NaMaster bandpower windows otherwise. Returns the bin index if this is not possible.
    """
    base_spec = spec[:-3] if spec.endswith("_bb") else spec
    try:
        if base_spec == "kk":
            bin_mat = np.loadtxt(
                data_dir
                + "/survey_data/data_planck_2018/lensing_official_like/binning_matrix.txt"
            ).reshape(9, -1)
            ells = np.arange(bin_mat.shape[1]) + 2
            return (bin_mat @ ells) / bin_mat.sum(axis=1), True
        if base_spec == "kaka":
            bin_mat = np.loadtxt(
                data_dir + "/survey_data/ACT_dr6_lensing/binning_matrix_ACT-DR6_Clkk.txt"
            )
            ells = np.arange(bin_mat.shape[1])
            return (bin_mat @ ells) / bin_mat.sum(axis=1), True
        if path_wsp is not None:
            import pymaster as nmt

            w = nmt.NmtWorkspace()
            w.read_from(path_wsp + f"/pymaster_workspace_{base_spec}.fits")
            bpw = w.get_bandpower_windows()
            # first (E or spin-0) component
            win = bpw[0, :, 0, :]
            ells = np.arange(win.shape[-1])
            ell_eff = (win @ ells) / win.sum(axis=-1)
            if len(ell_eff) == n_bin:
                return ell_eff, True
            LOGGER.warning(
                f"{spec}: workspace has {len(ell_eff)} bins but data has {n_bin}, using bin index"
            )
    except Exception as e:
        LOGGER.warning(f"{spec}: could not compute effective ells ({e}), using bin index")
    return np.arange(n_bin, dtype=float), False


def univariate_tests(x):
    """
    Univariate Gaussianity tests for each column of x (shape (n_reals, n_bin)).
    """
    n, n_bin = x.shape
    out = {
        "mean": np.mean(x, axis=0),
        "std": np.std(x, axis=0, ddof=1),
        "skewness": stats.skew(x, axis=0, bias=False),
        "excess_kurtosis": stats.kurtosis(x, axis=0, fisher=True, bias=False),
        "skewness_err": np.full(n_bin, np.sqrt(6.0 / n)),
        "kurtosis_err": np.full(n_bin, np.sqrt(24.0 / n)),
        "p_skewtest": np.full(n_bin, np.nan),
        "p_kurtosistest": np.full(n_bin, np.nan),
        "p_normaltest": np.full(n_bin, np.nan),
        "p_shapiro": np.full(n_bin, np.nan),
        "frac_beyond_3sigma": np.full(n_bin, np.nan),
    }
    for i in range(n_bin):
        xi = x[:, i]
        if np.std(xi) == 0:
            continue
        out["p_skewtest"][i] = stats.skewtest(xi).pvalue
        out["p_kurtosistest"][i] = stats.kurtosistest(xi).pvalue
        out["p_normaltest"][i] = stats.normaltest(xi).pvalue
        out["p_shapiro"][i] = stats.shapiro(xi).pvalue
        z = (xi - out["mean"][i]) / out["std"][i]
        out["frac_beyond_3sigma"][i] = np.mean(np.abs(z) > 3)
    return out


def multivariate_tests(x):
    """
    Multivariate Gaussianity tests of x (shape (n_reals, p)): Mardia's skewness and kurtosis
    and a KS test of the in-sample Mahalanobis distances against their exact distribution.
    """
    n, p = x.shape
    out = {"n": n, "p": p}
    if p < 1 or n <= p + 2:
        LOGGER.warning(f"Not enough realisations ({n}) for a {p}-dim multivariate test")
        return out, None

    xc = x - x.mean(axis=0)
    # biased (MLE) covariance for Mardia, as in the original definition
    cov_mle = xc.T @ xc / n
    # whiten through a Cholesky decomposition for numerical stability
    try:
        L = np.linalg.cholesky(cov_mle)
    except np.linalg.LinAlgError:
        LOGGER.warning("Covariance not positive definite, skipping multivariate test")
        return out, None
    z = np.linalg.solve(L, xc.T).T  # (n, p) whitened
    g = z @ z.T  # (n, n)

    b1 = np.sum(g**3) / n**2
    b2 = np.mean(np.diag(g) ** 2)
    stat_skew = n * b1 / 6.0
    dof_skew = p * (p + 1) * (p + 2) / 6.0
    stat_kurt = (b2 - p * (p + 2)) / np.sqrt(8.0 * p * (p + 2) / n)

    out["mardia_skewness"] = b1
    out["mardia_skewness_p"] = stats.chi2.sf(stat_skew, dof_skew)
    out["mardia_kurtosis"] = b2
    out["mardia_kurtosis_expected"] = p * (p + 2)
    out["mardia_kurtosis_z"] = stat_kurt
    out["mardia_kurtosis_p"] = 2 * stats.norm.sf(np.abs(stat_kurt))

    # in-sample squared Mahalanobis distances with the unbiased covariance:
    # d^2 * n / (n-1)^2 ~ Beta(p/2, (n-p-1)/2) under Gaussianity
    d2 = np.diag(g) * (n - 1) / n
    u = d2 * n / (n - 1) ** 2
    ks = stats.kstest(u, stats.beta(p / 2.0, (n - p - 1) / 2.0).cdf)
    out["mahalanobis_ks_stat"] = ks.statistic
    out["mahalanobis_ks_p"] = ks.pvalue
    return out, d2


def analysis_range_mask(spec, ell_eff, has_ells, setup_dict):
    """Bins whose effective ell is within the analysis [lmin, lmax] of the config."""
    base_spec = spec[:-3] if spec.endswith("_bb") else spec
    lmin = setup_dict.get(f"{base_spec}_lmin", None)
    lmax = setup_dict.get(f"{base_spec}_lmax", None)
    if not has_ells or lmin is None or lmax is None:
        return np.ones(len(ell_eff), dtype=bool), False
    return (ell_eff >= lmin) & (ell_eff <= lmax), True


def benjamini_hochberg(pvals):
    """Benjamini-Hochberg adjusted p-values (NaNs are ignored)."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = ok.sum()
    if m == 0:
        return adj
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(m)
    tmp[order] = np.minimum(ranked, 1.0)
    adj[ok] = tmp
    return adj


# --------------------------------------------------------------------------------------
# esub functions
# --------------------------------------------------------------------------------------


def main(indices, args):
    (
        setup_dict,
        spectra,
        data_dir,
        scratch_directory,
        output_fn,
        plot_fn,
        summary_fn,
        args,
    ) = setup(args)

    for index in indices:
        if index >= len(spectra):
            LOGGER.warning(
                f"Index {index} >= number of spectra ({len(spectra)}), nothing to do"
            )
            yield index
            continue

        spec = spectra[index]
        LOGGER.info(f"============> testing Gaussianity of {spec} (index {index})")

        with h5py.File(args.cls_database, mode="r") as f:
            cls, valid = load_realisations(f, spec, args.max_reals)
        x = cls[valid]
        n, n_bin = x.shape
        LOGGER.info(f"{spec}: {n} valid realisations out of {len(cls)}, {n_bin} bins")

        ell_eff, has_ells = get_effective_ells(spec, n_bin, args.path_wsp, data_dir)
        in_range, has_range = analysis_range_mask(spec, ell_eff, has_ells, setup_dict)

        uni = univariate_tests(x)
        multi_all, d2_all = multivariate_tests(x)
        multi_range, d2_range = multivariate_tests(x[:, in_range])

        to_save = {
            "ell_eff": ell_eff,
            "has_ells": has_ells,
            "in_range": in_range,
            "has_range": has_range,
            "n_reals": n,
            "standardised": ((x - uni["mean"]) / uni["std"]).astype(np.float32),
        }
        to_save.update({f"uni_{k}": v for k, v in uni.items()})
        to_save.update({f"multi_all_{k}": v for k, v in multi_all.items()})
        to_save.update({f"multi_range_{k}": v for k, v in multi_range.items()})
        if d2_all is not None:
            to_save["mahalanobis_all"] = d2_all
        if d2_range is not None:
            to_save["mahalanobis_range"] = d2_range

        for k, v in multi_range.items():
            LOGGER.info(f"{spec} [analysis range] {k}: {v}")

        np.savez(scratch_directory + f"/gauss_{index}.npz", spec=spec, **to_save)

        yield index


def merge(indices, args):
    (
        setup_dict,
        spectra,
        data_dir,
        scratch_directory,
        output_fn,
        plot_fn,
        summary_fn,
        args,
    ) = setup(args)

    results = {}
    for index in indices:
        if index >= len(spectra):
            continue
        try:
            npzfile = utils.check_and_load_npz_file(
                scratch_directory, index, prefix="gauss"
            )
        except Exception as e:
            LOGGER.error(f"Error loading npz file for index {index} with error {e}")
            continue
        spec = str(npzfile["spec"])
        results[spec] = {k: npzfile[k] for k in npzfile.files if k != "spec"}

    if len(results) == 0:
        LOGGER.error("No results found, nothing to merge")
        return

    specs_done = sorted(results.keys())

    # ---------------- multiple-testing correction across all bandpowers ----------------
    all_p = np.concatenate([results[s]["uni_p_normaltest"] for s in specs_done])
    n_tests = np.isfinite(all_p).sum()
    all_p_bh = benjamini_hochberg(all_p)
    start = 0
    for s in specs_done:
        nb = len(results[s]["uni_p_normaltest"])
        results[s]["uni_p_normaltest_bonferroni"] = np.minimum(
            results[s]["uni_p_normaltest"] * n_tests, 1.0
        )
        results[s]["uni_p_normaltest_bh"] = all_p_bh[start : start + nb]
        start += nb

    # ---------------- joint test on the full concatenated data vector ----------------
    joint = {}
    with h5py.File(args.cls_database, mode="r") as f:
        blocks, valid_tot = [], None
        for s in specs_done:
            cls, valid = load_realisations(f, s, args.max_reals)
            blocks.append(cls[:, results[s]["in_range"].astype(bool)])
            valid_tot = valid if valid_tot is None else (valid_tot & valid)
    x_joint = np.concatenate(blocks, axis=1)[valid_tot]
    joint, d2_joint = multivariate_tests(x_joint)
    LOGGER.info(f"Joint data vector test: {joint}")

    # ---------------- save everything ----------------
    with h5py.File(output_fn, "w") as f:
        f.attrs["cls_database"] = args.cls_database
        f.attrs["n_univariate_tests"] = n_tests
        for s in specs_done:
            grp = f.create_group(s)
            for k, v in results[s].items():
                grp.create_dataset(k, data=v)
        grp = f.create_group("joint")
        grp.create_dataset("spectra", data=np.array(specs_done, dtype="S"))
        for k, v in joint.items():
            grp.create_dataset(k, data=v)
        if d2_joint is not None:
            grp.create_dataset("mahalanobis", data=d2_joint)
    LOGGER.info(f"Saved results to {output_fn}")

    # ---------------- text summary ----------------
    lines = [
        f"Gaussianity tests of {args.cls_database}",
        f"alpha = {args.alpha}, number of univariate tests = {n_tests}",
        "",
        f"{'spectrum':<12}{'n':>6}{'nbin':>6}{'n_flag':>8}{'n_flag_BH':>10}"
        f"{'max|skew|/err':>15}{'max|kurt|/err':>15}"
        f"{'Mardia_skew_p':>15}{'Mardia_kurt_p':>15}{'Mahal_KS_p':>12}",
    ]
    for s in specs_done:
        r = results[s]
        rng = r["in_range"].astype(bool)
        sk = np.abs(r["uni_skewness"][rng] / r["uni_skewness_err"][rng])
        ku = np.abs(r["uni_excess_kurtosis"][rng] / r["uni_kurtosis_err"][rng])
        lines.append(
            f"{s:<12}{int(r['n_reals']):>6}{int(rng.sum()):>6}"
            f"{int(np.sum(r['uni_p_normaltest'][rng] < args.alpha)):>8}"
            f"{int(np.sum(r['uni_p_normaltest_bh'][rng] < args.alpha)):>10}"
            f"{np.nanmax(sk) if sk.size else np.nan:>15.2f}"
            f"{np.nanmax(ku) if ku.size else np.nan:>15.2f}"
            f"{float(r.get('multi_range_mardia_skewness_p', np.nan)):>15.3g}"
            f"{float(r.get('multi_range_mardia_kurtosis_p', np.nan)):>15.3g}"
            f"{float(r.get('multi_range_mahalanobis_ks_p', np.nan)):>12.3g}"
        )
    lines += ["", "Joint (concatenated, analysis-range bins):"]
    lines += [f"  {k}: {v}" for k, v in joint.items()]
    lines += ["", "Bandpowers with BH-corrected normaltest p < alpha:"]
    for s in specs_done:
        r = results[s]
        for i in np.where(r["uni_p_normaltest_bh"] < args.alpha)[0]:
            lines.append(
                f"  {s:<10} bin {i:>3} ell_eff={r['ell_eff'][i]:8.1f} "
                f"in_range={bool(r['in_range'][i])} skew={r['uni_skewness'][i]:+.3f} "
                f"kurt={r['uni_excess_kurtosis'][i]:+.3f} p_BH={r['uni_p_normaltest_bh'][i]:.2e}"
            )
    with open(summary_fn, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------------- plots ----------------
    try:
        make_plots(results, specs_done, joint, d2_joint, plot_fn, args.alpha)
        LOGGER.info(f"Saved plots to {plot_fn}")
    except Exception as e:
        LOGGER.error(f"Plotting failed with error {e}")


def make_plots(results, specs_done, joint, d2_joint, plot_fn, alpha):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    zgrid = np.linspace(-5, 5, 200)

    with PdfPages(plot_fn) as pdf:
        # joint Mahalanobis distribution
        if d2_joint is not None:
            n, p = joint["n"], joint["p"]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(d2_joint, bins=60, density=True, alpha=0.6, label="sims")
            dgrid = np.linspace(0, d2_joint.max(), 300)
            scale = (n - 1) ** 2 / n
            ax.plot(
                dgrid,
                stats.beta(p / 2.0, (n - p - 1) / 2.0).pdf(dgrid / scale) / scale,
                "k",
                label="Gaussian expectation",
            )
            ax.set_xlabel(r"$\chi^2$ (Mahalanobis distance$^2$)")
            ax.set_title(
                f"Joint data vector, p={p}, n={n}, KS p={joint['mahalanobis_ks_p']:.2g}"
            )
            ax.legend()
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        for s in specs_done:
            r = results[s]
            ell = r["ell_eff"]
            rng = r["in_range"].astype(bool)
            has_ells = bool(r["has_ells"])
            xlabel = r"$\ell_{\rm eff}$" if has_ells else "bin index"

            # --- summary statistics vs ell ---
            fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
            for ax, key, err, lab in [
                (axes[0], "uni_skewness", "uni_skewness_err", "skewness"),
                (axes[1], "uni_excess_kurtosis", "uni_kurtosis_err", "excess kurtosis"),
            ]:
                ax.fill_between(
                    ell, -2 * r[err], 2 * r[err], color="grey", alpha=0.3, label=r"$\pm2\sigma$"
                )
                ax.axhline(0, color="k", lw=0.8)
                ax.plot(ell[rng], r[key][rng], "o", color="C0", label="analysis range")
                ax.plot(ell[~rng], r[key][~rng], "o", color="C0", mfc="none", label="outside")
                ax.set_ylabel(lab)
            axes[0].legend(fontsize=8)
            axes[2].semilogy(ell, r["uni_p_normaltest"], "o", label="D'Agostino K$^2$")
            axes[2].semilogy(ell, r["uni_p_shapiro"], "s", mfc="none", label="Shapiro-Wilk")
            axes[2].semilogy(ell, r["uni_p_normaltest_bh"], "x", label="K$^2$ (BH-corrected)")
            axes[2].axhline(alpha, color="r", ls="--", lw=0.8)
            axes[2].set_ylabel("p-value")
            axes[2].set_xlabel(xlabel)
            axes[2].legend(fontsize=8)
            if has_ells and np.all(ell > 0):
                axes[2].set_xscale("log")
            title = f"{s}  (n={int(r['n_reals'])})"
            if "multi_range_mahalanobis_ks_p" in r:
                title += (
                    f"\nMardia skew p={float(r['multi_range_mardia_skewness_p']):.2g}, "
                    f"kurt p={float(r['multi_range_mardia_kurtosis_p']):.2g}, "
                    f"Mahalanobis KS p={float(r['multi_range_mahalanobis_ks_p']):.2g}"
                )
            axes[0].set_title(title, fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

            # --- histograms of the standardised Cl's per bandpower ---
            zs = r["standardised"]
            nb = zs.shape[1]
            ncol = min(4, nb)
            nrow = int(np.ceil(nb / ncol))
            fig, axes = plt.subplots(
                nrow, ncol, figsize=(3 * ncol, 2.4 * nrow), squeeze=False
            )
            for i in range(nrow * ncol):
                ax = axes.flat[i]
                if i >= nb:
                    ax.axis("off")
                    continue
                ax.hist(zs[:, i], bins=40, range=(-5, 5), density=True, alpha=0.6,
                        color="C0" if rng[i] else "C7")
                ax.plot(zgrid, stats.norm.pdf(zgrid), "k", lw=1)
                ax.set_yscale("log")
                ax.set_ylim(1e-4, 1)
                lab = f"$\\ell$={ell[i]:.0f}" if has_ells else f"bin {i}"
                ax.set_title(f"{lab}, p={r['uni_p_normaltest'][i]:.2g}", fontsize=8)
                ax.tick_params(labelsize=7)
            fig.suptitle(f"{s}: standardised bandpowers (grey: outside analysis range)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
