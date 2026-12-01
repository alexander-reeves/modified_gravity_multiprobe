"""JAX Limber angular power spectra for a DESI-LRG x ACT-DR6 x ISW 5x2pt analysis.

This module is a *self-contained* extraction of the JAX Limber approximation used in
the model-independent project, extended with an ISW (galaxy x CMB-temperature and
CMB-lensing x CMB-temperature) cross-spectrum kernel.

Vendored verbatim (with light edits) from
    /cluster/work/refregier/alexree/mi_project/scripts/utils.py
because that module cannot be imported wholesale in the ``mcmc_jax_new`` environment
(its top-level ``numpyro`` / ``diffrax`` / ``interpax`` imports are unavailable here):
    - ``interp2d`` (+ custom VJP)                       utils.py:91-127
    - ``theory_model_power_spectrum``                    utils.py:137-315

New in this file (NOT present in the mi_project Limber):
    - ``theory_isw_cross``      : ISW galaxy x T ("td") and kappa x T ("kat") cross-spectra
    - ``compute_5x2pt_theory``  : assembles the full ordered, bandpower-binned 5x2pt+ISW vector

Conventions (inherited from the mi_project Limber):
    * P(k) is the LINEAR matter power P(k, z=0) in Mpc^3 from cosmopower-jax (mpk_lin),
      k in 1/Mpc; redshift evolution is applied analytically via D(z)^2.
    * comoving distance chi in Mpc, H(z) in 1/Mpc (= H_phys / c).
    * background D(z), H(z), chi(z) come from jax_cosmo (free_lowz=False path); D is
      normalised to 1 at z=0.
"""

from typing import Dict

import jax
import jax.numpy as jnp

from jax_cosmo import Cosmology, background

_C_KMS = 299_792.458  # speed of light [km/s], matches the mi_project Limber kernels
T_CMB_K = 2.7255      # CMB monopole temperature [K]


# ============================================================================
# Custom VJP for 2-D linear interpolation (Limber integral speed-up)
# Vendored from mi_project/scripts/utils.py:91-127
# Equivalent to jnp.interp(x2d, xp, fp, left=0., right=0.) but avoids
# materialising a large Jacobian during the backward pass.
# ============================================================================
@jax.custom_vjp
def interp2d(x2d, xp, fp):
    """Linear interp of 1-D table (xp, fp) at arbitrary-shape x2d (zero outside range)."""
    return jnp.interp(x2d, xp, fp, left=0.0, right=0.0)


def _interp2d_fwd(x2d, xp, fp):
    idx = jnp.searchsorted(xp, x2d, side="right") - 1
    idx = jnp.clip(idx, 0, len(xp) - 2)
    dx = xp[idx + 1] - xp[idx]
    w = jnp.clip((x2d - xp[idx]) / dx, 0.0, 1.0)
    val = (1.0 - w) * fp[idx] + w * fp[idx + 1]
    in_range = (x2d >= xp[0]) & (x2d <= xp[-1])
    val = jnp.where(in_range, val, 0.0)
    return val, (idx, w, in_range, x2d, xp, fp)


def _interp2d_bwd(res, g):
    idx, w, in_range, x2d, xp, fp = res
    n = len(fp)
    g_masked = jnp.where(in_range, g, 0.0)
    g_fp = (
        jnp.zeros(n, dtype=fp.dtype)
        .at[idx.ravel()].add((g_masked * (1.0 - w)).ravel())
        .at[(idx + 1).ravel()].add((g_masked * w).ravel())
    )
    slope = (fp[idx + 1] - fp[idx]) / (xp[idx + 1] - xp[idx])
    g_x2d = jnp.where(in_range, g * slope, 0.0)
    return g_x2d, None, g_fp


interp2d.defvjp(_interp2d_fwd, _interp2d_bwd)


# ============================================================================
# Background assembly shared by the standard and the ISW kernels
# ============================================================================
def _background(z, D_z, H_z, z_high, D_high, H_high, cosmo_params, free_lowz):
    """Return (z_full, D_full, H_full, chi, a_z). Mirrors theory_model_power_spectrum."""
    if free_lowz:
        z_full = jnp.concatenate([z, z_high])
        D_full = jnp.concatenate([D_z, D_high])
        H_full = jnp.concatenate([H_z, H_high])
    else:
        h = cosmo_params["h"]
        cosmo = Cosmology(
            Omega_c=cosmo_params["omega_cdm"] / h**2,
            Omega_b=cosmo_params["omega_b"] / h**2,
            h=h,
            n_s=cosmo_params["n_s"],
            sigma8=0.8,          # amplitude irrelevant: growth_factor is normalised to 1 today
            Omega_k=0.0,
            w0=-1.0,
            wa=0.0,
        )
        z_full = jnp.concatenate([z, z_high])
        a_full = 1.0 / (1.0 + z_full)
        D_full = background.growth_factor(cosmo, a_full)
        # H(z)/c in 1/Mpc, from the dimensionless E(z). background.H is not used: its units differ
        # between jax_cosmo versions (km/s/(Mpc/h) upstream, km/s/Mpc in the local checkout).
        H_full = 100.0 * h * jnp.sqrt(background.Esqr(cosmo, a_full)) / _C_KMS

    dz = jnp.diff(z_full, prepend=0.0)
    chi = jnp.cumsum(dz / H_full)
    a_z = 1.0 / (1.0 + z_full)
    return z_full, D_full, H_full, chi, a_z


# ============================================================================
# Standard Limber angular power spectrum (clustering / lensing / cross)
# Vendored from mi_project/scripts/utils.py:137-315
# ============================================================================
def theory_model_power_spectrum(
    z: jnp.ndarray,
    D_z: jnp.ndarray,
    H_z: jnp.ndarray,
    z_high: jnp.ndarray,
    D_high: jnp.ndarray,
    H_high: jnp.ndarray,
    cosmo_params: Dict[str, float],
    n_z: jnp.ndarray,
    M,                       # matter power emulator (cosmopower-jax)
    M_growth=None,           # kept for API compatibility (unused)
    ells: jnp.ndarray = jnp.arange(600),
    bandpower_windows: jnp.ndarray | None = None,
    mode: str = "clustering",
    free_lowz: bool = False,
    mag_bias: float | None = None,
    shot_noise: float | None = None,
    pk_lin_precomputed=None,
) -> jnp.ndarray:
    """Limber-approximated C_ell for modes {clustering, lensing, cross}."""
    z = jnp.where(z == 0.0, z + 1e-5, z)

    # ---- Linear P(k, z=0) ----
    if pk_lin_precomputed is not None:
        pk_lin, k = pk_lin_precomputed
    else:
        keys_pk = ["omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "h"]
        input_dict_pk = {kk: jnp.array([cosmo_params[kk]]) for kk in keys_pk if kk in cosmo_params}
        input_dict_pk["z"] = jnp.array([0.0])
        pk_lin = M.predict(input_dict_pk)
        k = M.modes

    z_full, D_full, H_full, chi, a_z = _background(
        z, D_z, H_z, z_high, D_high, H_high, cosmo_params, free_lowz
    )

    if "omega_m" not in cosmo_params:
        cosmo_params["omega_m"] = (
            cosmo_params["omega_cdm"] + cosmo_params["omega_b"]
        ) / cosmo_params["h"] ** 2

    # ---- Window functions ----
    if mode == "clustering":
        w_gal = jnp.interp(z_full, n_z[:, 0], n_z[:, 1], left=0.0, right=0.0) * H_full * cosmo_params["bias"]
        w_mag = _mag_window(z_full, n_z, H_full, chi, a_z, cosmo_params, mag_bias)
        w_total = w_gal + w_mag
        w1, w2 = w_total, w_total
    elif mode == "lensing":
        w_lens = _lensing_window(chi, a_z, cosmo_params)
        w1, w2 = w_lens, w_lens
    elif mode == "cross":
        w_lens = _lensing_window(chi, a_z, cosmo_params)
        w_gal = jnp.interp(z_full, n_z[:, 0], n_z[:, 1], left=0.0, right=0.0) * H_full * cosmo_params["bias"]
        w_mag = _mag_window(z_full, n_z, H_full, chi, a_z, cosmo_params, mag_bias)
        w_total = w_gal + w_mag
        w1, w2 = w_total, w_lens
    else:
        raise ValueError("mode must be 'clustering', 'lensing', or 'cross'.")

    # ---- Limber integral ----
    k_eval = (ells[:, None] + 0.5) / chi[None, :]
    pk_interp = interp2d(k_eval, k, pk_lin)
    integrand = w1[None, :] * w2[None, :] * pk_interp * D_full[None, :] ** 2 / chi[None, :] ** 2
    cl = jnp.trapezoid(integrand, chi, axis=1)

    if bandpower_windows is not None:
        cl = (bandpower_windows[:, :, :, : cl.shape[0]] @ cl[: bandpower_windows.shape[3]])[0][:, 0]
    return cl


def _lensing_window(chi, a_z, cosmo_params):
    """CMB-lensing convergence kernel; source at chi_star = chi[-1] (grid must reach z~1090)."""
    chi_star = chi[-1]
    return (
        1.5 * 1e4 * cosmo_params["omega_m"] * cosmo_params["h"] ** 2
        / _C_KMS**2 * chi * (chi_star - chi) / (chi_star * a_z)
    )


def _mag_window(z_full, n_z, H_full, chi, a_z, cosmo_params, mag_bias):
    """Magnification-bias window (5s-2 term). Returns 0.0 if mag_bias is None."""
    if mag_bias is None:
        return 0.0
    nz = jnp.interp(z_full, n_z[:, 0], n_z[:, 1], left=0.0, right=0.0)
    dn_dchi = nz * H_full
    p_chi = dn_dchi / jnp.trapezoid(dn_dchi, chi)
    sep = chi[None, :] - chi[:, None]
    mask = jnp.triu(jnp.ones_like(sep))
    I_chi = jnp.trapezoid(p_chi[None, :] * sep / chi[None, :] * mask, chi, axis=1)
    prefac = 1.5 * (100.0**2) * cosmo_params["omega_m"] * cosmo_params["h"] ** 2 / _C_KMS**2
    return (5.0 * mag_bias - 2.0) * prefac * chi / a_z * I_chi


# ============================================================================
# NEW: ISW cross-spectra (galaxy x T and kappa x T)
# ============================================================================
def theory_isw_cross(
    z, D_z, H_z, z_high, D_high, H_high,
    cosmo_params: Dict[str, float],
    n_z: jnp.ndarray,
    M,
    M_growth=None,
    ells: jnp.ndarray = jnp.arange(256),
    bandpower_windows: jnp.ndarray | None = None,
    submode: str = "galaxy",     # {"galaxy" -> td, "kappa" -> kat}
    free_lowz: bool = False,
    pk_lin_precomputed=None,
    t_cmb: float = T_CMB_K,
) -> jnp.ndarray:
    """ISW cross angular power spectrum C_ell^{xT}, x in {galaxy, kappa}.

    Derived in the same conventions as ``theory_model_power_spectrum``.  The linearly
    growth-suppressed Newtonian potential obeys Phi(k,z) ~ g(z) delta_m(k,0) with
    g(z) = D(z)(1+z) = D/a (Poisson, sub-horizon).  The ISW temperature source is
    Delta T/T = 2 int dchi dPhi/deta, giving the radial kernel

        W_T(chi) = 3 Omega_m H0^2 / c^2 * (1/k^2) * H(z) * dg/dz .

    Cross with the galaxy (density x D) or convergence (w_lens x D) tracer, using
    k = (ell+1/2)/chi so 1/k^2 = chi^2/(ell+1/2)^2 cancels the Limber 1/chi^2:

        C_ell^{xT} = T_CMB * 3 Omega_m H0^2/c^2 / (ell+1/2)^2
                     * int dchi  W_x(chi) * D(chi) * H(chi) * dg/dz * P((ell+1/2)/chi, 0)

    where W_x = n(z) H b  (galaxy, "td")  or  W_x = w_lens  (convergence, "kat").
    """
    z = jnp.where(z == 0.0, z + 1e-5, z)

    if pk_lin_precomputed is not None:
        pk_lin, k = pk_lin_precomputed
    else:
        keys_pk = ["omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "h"]
        input_dict_pk = {kk: jnp.array([cosmo_params[kk]]) for kk in keys_pk if kk in cosmo_params}
        input_dict_pk["z"] = jnp.array([0.0])
        pk_lin = M.predict(input_dict_pk)
        k = M.modes

    z_full, D_full, H_full, chi, a_z = _background(
        z, D_z, H_z, z_high, D_high, H_high, cosmo_params, free_lowz
    )

    if "omega_m" not in cosmo_params:
        cosmo_params["omega_m"] = (
            cosmo_params["omega_cdm"] + cosmo_params["omega_b"]
        ) / cosmo_params["h"] ** 2

    # Growth-derivative factor of the ISW kernel: d/dz [ D(z)(1+z) ]
    g_z = D_full * (1.0 + z_full)
    dg_dz = jnp.gradient(g_z, z_full)

    # Non-temperature tracer window (carries one factor of D via D_full below)
    if submode == "galaxy":
        w_x = jnp.interp(z_full, n_z[:, 0], n_z[:, 1], left=0.0, right=0.0) * H_full * cosmo_params["bias"]
    elif submode == "kappa":
        w_x = _lensing_window(chi, a_z, cosmo_params)
    else:
        raise ValueError("submode must be 'galaxy' or 'kappa'.")

    prefac = 3.0 * 1e4 * cosmo_params["omega_m"] * cosmo_params["h"] ** 2 / _C_KMS**2

    k_eval = (ells[:, None] + 0.5) / chi[None, :]
    pk_interp = interp2d(k_eval, k, pk_lin)
    radial = w_x * D_full * H_full * dg_dz          # (n_chi,)
    integrand = radial[None, :] * pk_interp          # (n_ell, n_chi)
    cl = t_cmb * prefac / (ells + 0.5) ** 2 * jnp.trapezoid(integrand, chi, axis=1)

    if bandpower_windows is not None:
        cl = (bandpower_windows[:, :, :, : cl.shape[0]] @ cl[: bandpower_windows.shape[3]])[0][:, 0]
    return cl


# ============================================================================
# Full ordered 5x2pt+ISW theory vector
# ============================================================================
# Fixed spectra order matching the UFalcon sim-covariance HDF5 (78 data points):
SPECTRA = (
    [f"dd_{i}{i}" for i in range(1, 5)]     # 4 x 5 bins
    + [f"kad_{i}" for i in range(1, 5)]     # 4 x 5 bins
    + [f"td_{i}" for i in range(1, 5)]      # 4 x 4 bins
    + ["kat"]                               # 4 bins
    + ["kaka"]                              # 18 bins
)


def _bin_num(spec):
    """First digit of a spectrum label -> tomographic bin index (1..4)."""
    for ch in spec:
        if ch.isdigit():
            return int(ch)
    return None


def compute_5x2pt_theory(
    cosmo_params: Dict[str, float],
    z, D_z, H_z, z_high, D_high, H_high,
    nz_dict: Dict[str, jnp.ndarray],
    bpw_dict: Dict[str, jnp.ndarray],
    act_binmat: jnp.ndarray,
    M,
    pk_lin_precomputed,
    free_lowz: bool = False,
    ells_dd=None,
    ells_isw=None,
    ells_kaka=None,
    include_mag: bool = False,
    native_kaka: bool = False,
    t_cmb: float = T_CMB_K,
):
    """Assemble the bandpower-binned 5x2pt+ISW theory in ``SPECTRA`` order.

    ``cosmo_params`` must contain ``bias_d{1..4}`` (galaxy bias) and may contain
    ``mag_bias_d{1..4}`` (magnification slope; omitted -> no magnification term).
    ``bpw_dict[spec]`` are NaMaster bandpower windows for dd/kad/td/kat; ``act_binmat``
    is the ACT DR6 (18, 3000) binning matrix for kaka.

    Returns
    -------
    * ``native_kaka=False`` (default): a single ``(1, 78)`` fully-binned vector, with the
      kaka block binned here with ``act_binmat`` (no ACT N0/N1 lensing correction).
    * ``native_kaka=True``: the two-block list ``[non_kaka (1, 60), kaka_unbinned (1, n_ell)]``
      expected by ``general_lss``'s emu_model_list=[None, None] with a native ACT DR6 kaka
      path. UPanda then applies the (CMB-marginalized) N0/N1 lensing-likelihood correction and
      bins the kaka block itself. ``kaka_unbinned`` is C_kk starting at ell=2 (UPanda prepends
      the ell=0,1 zeros).
    """
    if ells_dd is None:
        ells_dd = jnp.arange(400)      # dd/kad windows carry ~98% of weight below l~300
    if ells_isw is None:
        ells_isw = jnp.arange(200)     # td/kat windows are entirely below l~100
    if ells_kaka is None:
        ells_kaka = jnp.arange(2, 1800)  # covers the ACT DR6 kaka bandpowers used here

    # Compute the background (D, H) ONCE for this cosmology and reuse for every spectrum
    # (it does not depend on the spectrum). The per-kernel _background is then called with
    # free_lowz=True, which just re-does the cheap chi=cumsum(dz/H) and skips the growth ODE.
    if not free_lowz:
        _, D_full, H_full, _, _ = _background(
            z, D_z, H_z, z_high, D_high, H_high, cosmo_params, free_lowz=False
        )
        z_bg, D_bg, H_bg = z, D_full, H_full
        zhi_bg = z_high if z_high is not None else jnp.asarray([])
        Dhi_bg = jnp.asarray([]); Hhi_bg = jnp.asarray([])
        use_free = True
    else:
        z_bg, D_bg, H_bg = z, D_z, H_z
        zhi_bg, Dhi_bg, Hhi_bg = z_high, D_high, H_high
        use_free = True

    def _tmps(cp, nzz, ells, bpw, mode):
        return theory_model_power_spectrum(
            z_bg, D_bg, H_bg, zhi_bg, Dhi_bg, Hhi_bg, cp, nzz, M,
            ells=ells, bandpower_windows=bpw, mode=mode,
            free_lowz=use_free, mag_bias=cp.get("_mag"), pk_lin_precomputed=pk_lin_precomputed,
        )

    def _isw(cp, nzz, ells, bpw, submode):
        return theory_isw_cross(
            z_bg, D_bg, H_bg, zhi_bg, Dhi_bg, Hhi_bg, cp, nzz, M,
            ells=ells, bandpower_windows=bpw, submode=submode,
            free_lowz=use_free, pk_lin_precomputed=pk_lin_precomputed, t_cmb=t_cmb,
        )

    non_kaka_blocks = []
    kaka_unbinned = None
    for spec in SPECTRA:
        num = _bin_num(spec)
        cp = dict(cosmo_params)
        if num is not None:
            cp["bias"] = cosmo_params[f"bias_d{num}"]
            cp["_mag"] = cosmo_params.get(f"mag_bias_d{num}") if include_mag else None
        else:
            cp["_mag"] = None

        if spec.startswith("dd_"):
            non_kaka_blocks.append(_tmps(cp, nz_dict[spec], ells_dd, bpw_dict[spec], "clustering"))
        elif spec.startswith("kad_"):
            non_kaka_blocks.append(_tmps(cp, nz_dict[spec], ells_dd, bpw_dict[spec], "cross"))
        elif spec.startswith("td_"):
            non_kaka_blocks.append(_isw(cp, nz_dict[spec], ells_isw, bpw_dict[spec], "galaxy"))
        elif spec == "kat":
            non_kaka_blocks.append(_isw(cp, nz_dict["kat"], ells_isw, bpw_dict["kat"], "kappa"))
        elif spec == "kaka":
            kaka_unbinned = _tmps(cp, nz_dict["kaka"], ells_kaka, None, "lensing")  # ell=2..
        else:
            raise ValueError(f"unhandled spectrum {spec}")

    non_kaka = jnp.concatenate(non_kaka_blocks)          # (60,)

    if native_kaka:
        # Two-block form for general_lss (emu_model_list=[None, None]); UPanda applies the
        # ACT N0/N1 lensing-likelihood correction and bins the kaka block itself.
        return [non_kaka[None, :], kaka_unbinned[None, :]]

    # Single fully-binned (1, 78) vector: bin kaka here with the ACT matrix (no N0/N1).
    ckk = jnp.zeros(act_binmat.shape[1]).at[ells_kaka].set(kaka_unbinned)
    return jnp.concatenate([non_kaka, act_binmat @ ckk])[None, :]
