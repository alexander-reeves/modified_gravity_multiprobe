from typing import Dict

from swiftcl.cl import ClComp
import jax.numpy as jnp

import jax_cosmo.constants as const
from jax_cosmo import Cosmology, background

from UPanda import integrated_model_jax as integrated_model

from interpax import interp1d

_C_KMS = 299_792.458  # speed of light [km/s], matches the mi_project Limber kernels
T_CMB_K = 2.7255      # CMB monopole temperature [K]

def swiftcl_classes(z_bg, zhi_bg, k, ells_dd=None, ells_isw=None, ells_kaka=None):

    if ells_dd is None:
        ells_dd = jnp.arange(400)      # dd/kad windows carry ~98% of weight below l~300
    if ells_isw is None:
        ells_isw = jnp.arange(200)     # td/kat windows are entirely below l~100
    if ells_kaka is None:
        ells_kaka = jnp.arange(2, 1800)  # covers the ACT DR6 kaka bandpowers used here

    cl_dd = ClComp(z1=[z_bg[0], z_bg[-1]],
        z2=[z_bg[0], z_bg[-1]],
        k=k,
        l=ells_dd,
        contr1="g",
        contr2="g",
        jit=False,
    )

    cl_kad = ClComp(z1=[z_bg[0], z_bg[-1]],
        z2=[zhi_bg[0], zhi_bg[-1]],
        k=k,
        l=ells_dd,
        contr1="g",
        contr2="CMB_k",
        jit=False,
    )
    
    cl_td = ClComp(z1=[z_bg[0], z_bg[-1]],
        z2=[zhi_bg[0], zhi_bg[-1]],
        k=k,
        l=ells_isw,
        contr1="g",
        contr2="CMB_T",
        jit=False,
    )

    cl_kat = ClComp(z1=[zhi_bg[0], zhi_bg[-1]],
        z2=[zhi_bg[0], zhi_bg[-1]],
        k=k,
        l=ells_isw,
        contr1="CMB_k",
        contr2="CMB_T",
        jit=False,
    )

    cl_kaka = ClComp(z1=[zhi_bg[0], zhi_bg[-1]],
        z2=[zhi_bg[0], zhi_bg[-1]],
        k=k,
        l=ells_kaka,
        contr1="CMB_k",
        contr2="CMB_k",
        jit=False,
    )

    return {'cl_dd': cl_dd, 'cl_kad': cl_kad, 'cl_td': cl_td, 'cl_kat': cl_kat, 'cl_kaka': cl_kaka}


def _background(z, z_high, cosmo_params): 
    """Return (z_full, D_full, H_full, chi, a_z). Mirrors theory_model_power_spectrum."""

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
    const.H0 = h * 100.0
    z_full = jnp.concatenate([z, z_high])
    a_full = 1.0 / (1.0 + z_full)
    D_full = background.growth_factor(cosmo, a_full)
    Dk_full = jnp.tile(D_full[:, None], (1, len(k)))
    H_full = background.H(cosmo, a_full)
    f_full = background.growth_rate(cosmo, a_full)

    dz = jnp.diff(z_full, prepend=0.0)
    chi_full = jnp.cumsum(dz / H_full*const.c)
    #chi_full = background.radial_comoving_distance(cosmo, a_full) / h
    return z_full, Dk_full, H_full, chi_full, f_full 

def _as_input(x):
    # Python float, np.float64, 0-d or (1,) arrays, or JAX tracers -> jnp array of shape (1,) and default float dtype
    return jnp.asarray([x]) 
 
def _background_MG(model_path, z, z_high, params):
    inp = {"omega_b":   _as_input(params["omega_b"]),
           "omega_cdm": _as_input(params["omega_cdm"]),
           "h":         _as_input(params["h"]),
           "n_s":       _as_input(params["n_s"]),
           "ln10As":    _as_input(params["ln10^{10}A_s"]),
           "m_nu":      _as_input(params.get("m_nu", 0.0)),
           "sigma0":    _as_input(params.get("sigma0", 0.0)),
           "mu0":       _as_input(params.get("mu0", 0.0)),
           "w0":        _as_input(params.get("w0", -1.0)),
           "wa":        _as_input(params.get("wa", 0.0)),
           }

    print(inp)

    M_pk = integrated_model.IntegratedModel(None, None, None, None)
    M_pk.restore(f"{model_path}/pklin_mgcamb_w0wa")
    M_H = integrated_model.IntegratedModel(None, None, None, None)
    M_H.restore(f"{model_path}/hz_mgcamb_w0wa")
    #M_chi = integrated_model.IntegratedModel(None, None, None, None)
    #M_chi.restore(f"{model_path}/chiz_mgcamb_w0wa")

    z_full = jnp.concatenate([z, z_high])
    Pk = M_pk.predict(inp).reshape((len(z_full), -1))
    Pk_z0 = Pk[0,:]
    D_k = jnp.sqrt(Pk/Pk_z0)
    H_full = M_H.predict(inp)[0]
    print(H_full.shape)
    #chi_full = M_chi.predict(inp)

    dz = jnp.diff(z_full, prepend=0.0)
    chi_full = jnp.cumsum(dz / H_full*const.c)

    # f = dlnD/dlna = -(1+z) dlnD/dz, from the exact derivative of a cubic interpolant of lnD(z)
    dlnD_dz = interp1d(z_full, z_full, jnp.log(D_k), method="cubic", derivative=1)
    f_full = -(1 + z_full)[:, None] * dlnD_dz

    return z_full, D_k, H_full, chi_full, f_full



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
    swiftcl_classes: Dict[str, ClComp],
    z, z_high,
    k,
    nz_dict: Dict[str, jnp.ndarray],
    bpw_dict: Dict[str, jnp.ndarray],
    act_binmat: jnp.ndarray,
    ells_dd=None,
    ells_isw=None,
    ells_kaka=None,
    include_mag: bool = False,
    native_kaka: bool = False,
    t_cmb: float = T_CMB_K,
    MG: bool = True,
    model_path: str = None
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

    if MG == True :
       z_full, Dk_full, H_full, chi_full, f_full = _background_MG(
        model_path, z, z_high, cosmo_params
        )
    else:
        z_full, Dk_full, H_full, chi_full, f_full = _background(
        z, z_high, cosmo_params
        )
    z_bg, D_bg, H_bg, chi_bg = z, Dk_full[:len(z)], H_full[:len(z)], chi_full[:len(z)]
    zhi_bg = z_full; chihi_bg = chi_full
    Dhi_bg = Dk_full
    Hhi_bg = H_full; fhi_bg = f_full

    def get_cls(spec, cp):
        
        if spec.startswith("dd_"):
            w_gal = jnp.interp(z_bg, nz_dict[spec][:, 0], nz_dict[spec][:, 1], left=0.0, right=0.0)
            n_gal = jnp.vstack((z_bg, w_gal)).T
            cl = swiftcl_classes['cl_dd'].C_l(
                n_gal,
                n_gal,
                chi_bg,
                chi_bg,
                D_bg,
                D_bg,
                k,
                H_bg,
                H_bg,
                H0=cp["h"] * 100,
                O_m=(cp["omega_cdm"] + cp["omega_b"])/cp['h']**2,
                b_g1 = cp['bias'],
                b_g2 = cp['bias'],)
            
        elif spec.startswith("kad_"):
            w_gal = jnp.interp(z_bg, nz_dict[spec][:, 0], nz_dict[spec][:, 1], left=0.0, right=0.0)
            n_gal = jnp.vstack((z_bg, w_gal)).T
            n_cmb = jnp.vstack((zhi_bg, jnp.ones_like(zhi_bg))).T
            cl = swiftcl_classes['cl_kad'].C_l(
                n_gal,
                n_cmb,
                chi_bg,
                chihi_bg,
                D_bg,
                Dhi_bg,
                k,
                H_bg,
                Hhi_bg,
                H0=cp["h"] * 100,
                O_m=(cp["omega_cdm"] + cp["omega_b"])/cp['h']**2,
                b_g1 = cp['bias'],)

        elif spec.startswith("td_"):
            w_gal = jnp.interp(z_bg, nz_dict[spec][:, 0], nz_dict[spec][:, 1], left=0.0, right=0.0)
            n_gal = jnp.vstack((z_bg, w_gal)).T
            n_cmb = jnp.vstack((zhi_bg, jnp.ones_like(zhi_bg))).T
            cl = swiftcl_classes['cl_td'].C_l(
                n_gal,
                n_cmb,
                chi_bg,
                chihi_bg,
                D_bg,
                Dhi_bg,
                k,
                H_bg,
                Hhi_bg,
                H0=cp["h"] * 100,
                O_m=(cp["omega_cdm"] + cp["omega_b"])/cp['h']**2,
                f2 = fhi_bg,
                b_g1 = cp['bias'])

        elif spec == "kat":
            w_gal = jnp.interp(z_bg, nz_dict["kat"][:, 0], nz_dict["kat"][:, 1], left=0.0, right=0.0)
            n_gal = jnp.vstack((z_bg, w_gal)).T
            n_cmb = jnp.vstack((zhi_bg, jnp.ones_like(zhi_bg))).T
            cl = swiftcl_classes['cl_kat'].C_l(
                n_cmb,
                n_cmb,
                chihi_bg,
                chihi_bg,
                Dhi_bg,
                Dhi_bg,
                k,
                Hhi_bg,
                Hhi_bg,
                H0=cp["h"] * 100,
                O_m=(cp["omega_cdm"] + cp["omega_b"])/cp['h']**2,
                f2 = fhi_bg)

        elif spec == "kaka":
            n_cmb = jnp.vstack((zhi_bg, jnp.ones_like(zhi_bg))).T
            cl = swiftcl_classes['cl_kaka'].C_l(
                n_cmb,
                n_cmb,
                chihi_bg,
                chihi_bg,
                Dhi_bg,
                Dhi_bg,
                k,
                Hhi_bg,
                Hhi_bg,
                H0=cp["h"] * 100,
                O_m=(cp["omega_cdm"] + cp["omega_b"])/cp['h']**2)

        else:
            raise ValueError(f"unhandled spectrum {spec}")

        if spec in bpw_dict:
            cl = (bpw_dict[spec][:, :, :, : cl.shape[0]] @ cl[: bpw_dict[spec].shape[3]])[0][:, 0]
        return cl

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
        
        if spec == "kaka":
            kaka_unbinned = get_cls(spec, cp)
        else:
            non_kaka_blocks.append(get_cls(spec, cp))


    non_kaka = jnp.concatenate(non_kaka_blocks)          # (60,)

    if native_kaka:
        # Two-block form for general_lss (emu_model_list=[None, None]); UPanda applies the
        # ACT N0/N1 lensing-likelihood correction and bins the kaka block itself.
        return [non_kaka[None, :], kaka_unbinned[None, :]]

    # Single fully-binned (1, 78) vector: bin kaka here with the ACT matrix (no N0/N1).
    ckk = jnp.zeros(act_binmat.shape[1]).at[ells_kaka].set(kaka_unbinned)
    return jnp.concatenate([non_kaka, act_binmat @ ckk])[None, :]