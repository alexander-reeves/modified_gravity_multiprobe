# MG parametrization notes — flag choice and the EFTofDE → (μ, Σ) mapping

These notes document the modified-gravity (MG) flags used by the MGCAMB emulator configs
in this directory and what they imply for mapping an EFT-of-dark-energy (EFTofDE)
description onto our μ–Σ parametrization. Verified June 2026 against our build's Fortran
source `local_packages/MGCamb/fortran/mgcamb.f90` and the references listed at the end.

## Our flag choice

`mg_fixed` in `emulator_config_{cmb,hz,pklin}.yaml`:

```yaml
mg_fixed:
    MG_flag: 1
    pure_MG_flag: 2
    musigma_par: 1
```

This selects MGCAMB's **DES μ–Σ** parametrization. Sampled MG parameters: `mu0`, `sigma0`.
The background is ΛCDM (`DE_model = 0`, w = −1), so H(z) and χ(z) are **independent** of
μ₀, σ₀ (hence `emulator_config_chiz.yaml` does not sample them and sets no MG block).

This is the route validated in `notebooks/validate_zgrid_mgcamb/validate_zgrid_mgcamb.ipynb`
(GR limit μ₀=σ₀=0 recovers P_GR to ≲1e-6). We deliberately use it instead of the
"direct μ–Σ" route (`MG_flag=5`), which is the *same* DES model but feeds Σ straight into
the Weyl equation and silently relies on unset `set_mgparams` defaults.

## Exact functions this selects

With Ω_DE(a) the dark-energy density fraction at scale factor a and Ω_DE,0 = `omegav`
(MGCAMB computes Ω_DE(a) = grhov_t / 3H²):

- μ(a) = 1 + μ₀ · Ω_DE(a)/Ω_DE,0          [`MGCAMB_Mu`, `pure_MG_flag==2`, DES; mgcamb.f90 ~760–761]
- Σ(a) = 1 + σ₀ · Ω_DE(a)/Ω_DE,0
- γ(a) = 2 Σ(a)/μ(a) − 1                   [`MGCAMB_Gamma`; mgcamb.f90 ~1207–1210]

Both μ and Σ are **scale-independent** and tied to the Ω_DE(a) time template.
GR limit: μ₀ = σ₀ = 0 ⟹ μ = Σ = 1.

## Definitions (so the EFT link is unambiguous)

Following Pogosian & Silvestri (2016) [arXiv:1606.05339], Eqs. 5–7:

- μ ≡ G_eff/G modifies the Poisson equation for the Newtonian potential Ψ:
  k²Ψ = −4πG a² μ(a,k) ρΔ.            (their Eq. 5)
- Σ modifies the Weyl (lensing / ISW) potential Φ+Ψ:
  k²(Φ+Ψ) = −8πG a² Σ(a,k) ρΔ.        (their Eq. 7)
- γ ≡ Φ/Ψ (Eq. 6), with Σ = (μ/2)(1+γ).

These are exactly the quantities weak lensing (5x2pt) and the ISW effect respond to.

## EFTofDE → (μ, Σ) mapping

In the EFT/α basis (Bellini & Sawicki 2014) a Horndeski model is fixed by the background
{H(a), Ω_DE(a), w(a)} plus α_K (kineticity), α_B (braiding), α_M = d ln M²/d ln a
(Planck-mass run), α_T (tensor-speed excess), and the effective Planck mass M*². In the
quasi-static (QS), sub-horizon limit μ and Σ are closed-form rational functions of
{α_M, α_B, α_T, c_s², M*²} and the background — Pogosian & Silvestri (2016) Eqs. 22–28,
with m₀² the bare Planck mass:

- Large scales (k/a ≪ scalar mass):
  μ₀ = (m₀²/M*²)(1+α_T),  Σ₀ = (m₀²/M*²)(1+α_T/2).
- Small scales (k/a ≫ scalar mass):
  μ∞ = (m₀²/M*²)(1+α_T+β_ξ²),
  Σ∞ = (m₀²/M*²)(1+α_T/2+(β_ξ²+β_B β_ξ/2)/2),  where β_B, β_ξ encode α_B, α_M, c_s².

Consequences:

- GR: all α = 0, M*² = m₀² ⟹ μ = Σ = 1.
- Gravitational slip (μ ≠ Σ) at large scales requires α_T ≠ 0; with α_T = 0
  (post-GW170817) the large-scale μ₀ = Σ₀ regardless of α_M, and any slip then comes from
  the braiding/running terms (α_B, α_M) and is **scale-dependent** (μ∞ ≠ Σ∞).
- Viability/consistency: for Horndeski, μ−1 and Σ−1 must have the same sign
  ((Σ−1)(μ−1) ≥ 0), and μ∞ ≥ μ₀ (β_ξ² ≥ 0, attractive fifth force).
- General models carry residual scale dependence (scalar Compton mass) that the DES form
  drops.

## What our 2-parameter form therefore is

The DES (μ₀, σ₀) ansatz is a **projection/truncation** of the QS map: drop the scale
dependence and force the time dependence to the fixed template ∝ Ω_DE(a)/Ω_DE,0, then read
off amplitudes μ₀ = (μ−1)/(Ω_DE/Ω_DE,0), σ₀ = (Σ−1)/(Ω_DE/Ω_DE,0). It is exact only for
models whose QS μ, Σ are scale-independent and track Ω_DE(a); otherwise it is a lossy
effective description. For full EFT fidelity use MGCAMB's reconstruction route
(`MG_flag=5, muSigma_flag=4`, tabulated μ(a), Σ(a)) or EFTCAMB/hi_class with the α
functions directly.

## Sources (verified June 2026)

- DES μ–Σ time template (μ=1+μ₀Ω_DE/Ω_DE,0, Σ=1+σ₀Ω_DE/Ω_DE,0) and γ=2Σ/μ−1: verified
  directly in our build's source, `local_packages/MGCamb/fortran/mgcamb.f90`
  (`MGCAMB_Mu` lines ~760–761, `MGCAMB_Gamma` lines ~1207–1210).
- μ, Σ definitions (Eqs. 5–7), QS α-function map (Eqs. 22–28), consistency relation:
  Pogosian & Silvestri 2016, arXiv:1606.05339.
- Flag/parametrization taxonomy (μ–γ / μ–Σ / Q–R / direct μ–Σ / reconstruction): MGCAMB
  methods paper arXiv:2305.05667 and the MGCAMB repository
  (github.com/sfu-cosmo/MGCAMB, MGCAMB_v4).
