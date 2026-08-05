# MG parametrization notes — flag choice and the EFTofDE → (μ, Σ) mapping

These notes document the modified-gravity (MG) flags used by the MGCAMB emulator configs
in this directory and what they imply for mapping an EFT-of-dark-energy (EFTofDE)
description onto our μ–Σ parametrization. Verified June 2026 against our build's Fortran
source `local_packages/MGCamb/fortran/mgcamb.f90` and the references listed at the end.

## Our flag choice

`mg_fixed` in **all five** `emulator_config_*.yaml` (verified August 2026):

```yaml
mg_fixed:
    MG_flag: 5
    muSigma_flag: 1
    pure_MG_flag: 2
    musigma_par: 1
    DE_model: 2        # CPL w(a) = w0 + (1-a) wa
    MGDE_pert: true    # evolve DE perturbations for w /= -1
```

This selects MGCAMB's **DES μ–Σ** parametrization on a **CPL** background.
Sampled MG parameters: `mu0`, `sigma0`, `w0` (→ `w0DE`), `wa` (→ `waDE`).

### The sub-flags are not optional

`MG_flag` alone is **not** enough. `set_mgparams` defaults `pure_MG_flag = muSigma_flag = 1`,
which routes `MG_flag=5` into the **BZ μ–γ branch** with hardcoded `B1=1.333, lambda1_2=1000`
(mgcamb.f90 L821–826) — a fixed f(R)-like model that **never reads `mu0`/`sigma0`**.
Measured with `MG_flag: 5` as the only MG key:

| config | P(k=0.1, z=0) | vs GR |
|---|---|---|
| `MG_flag=5` alone, μ₀=0 / 1 / 2 | 5754.49 (identical for all three) | +5.8% |
| `MG_flag=5` + sub-flags, μ₀=0 | 5441.42 | 1.000000 |
| `MG_flag=5` + sub-flags, μ₀=1 | 6946.97 | 1.2767 |

i.e. sampling μ₀/σ₀ without the sub-flags produces training data in which those inputs are
**pure noise** and a spurious MG model is baked into every sample. `MG_flag=1, pure_MG_flag=2,
musigma_par=1` and `MG_flag=5, muSigma_flag=1, pure_MG_flag=2, musigma_par=1` were checked to
agree to all printed digits (23502.26739621 / 5861.48750747), so the two routes are
interchangeable *once the sub-flags are explicit*.

### `MGDE_pert: true` is mandatory, not a preference

`TDarkEnergyFluid_Init` allocates `num_perturb_equations = 2` whenever
`MG_flag /= 0 .and. .not. MGDE_const` (DarkEnergyFluid.f90 L96–102), i.e. for any w ≠ −1,
but the DE perturbations are only *initialised and evolved* when `MGDE_pert` is also true
(equations_MG.f90 L2466, L2700, L3141). With `DE_model=2, w0/=-1` and `MGDE_pert=false`
those two ODE slots are allocated and never written → uninitialised memory →
`free(): invalid pointer` and a **hard process abort** (not a catchable Python exception,
so the generator's per-sample `try/except` cannot contain it — one bad sample kills the job).

Verified: `pk_cpl` (w0=−0.7, wa=−0.6, `MGDE_pert=false`) aborts; the same point with
`MGDE_pert=true` returns P=5555.23. `DE_model=2` at w0=−1, wa=0 reproduces ΛCDM exactly
(5861.4875 both ways), confirming the CPL branch reduces correctly.

## Exact functions this selects

With Ω_DE(a) the dark-energy density fraction at scale factor a and Ω_DE,0 = `omegav`
(MGCAMB computes Ω_DE(a) = grhov_t / 3H²):

- μ(a) = 1 + μ₀ · Ω_DE(a)/Ω_DE,0          [`MGCAMB_Mu`, `pure_MG_flag==2`, DES; mgcamb.f90 L851–852]
- Σ(a) = 1 + σ₀ · Ω_DE(a)/Ω_DE,0          [`MGCAMB_Gamma`; mgcamb.f90 L1287–1289]
- γ(a) = 2 Σ(a)/μ(a) − 1

Both μ and Σ are **scale-independent** and tied to the Ω_DE(a) time template.
GR limit: μ₀ = σ₀ = 0 ⟹ μ = Σ = 1.

### The Ω_DE(a) in the template is the *live* one, not a ΛCDM stand-in

In code, `omegaDE_t = mg_cache%grhov_t / (3 · mg_cache%adotoa²)`, and `grhov_t` is whatever
`MGCAMB_DarkEnergy` produced for the active `DE_model` — so under `DE_model=2` the μ/Σ time
template automatically follows the **CPL** Ω_DE(a), with no extra wiring needed.

Confirmed numerically (Aug 2026) on a deliberately strong CPL background (w0=−0.7, wa=−0.6,
μ₀=1), by integrating the sub-horizon growth ODE in Python under two competing hypotheses:

| | P(μ₀=1)/P(GR) at z=0 |
|---|---|
| MGCAMB (measured, k/h = 0.05 / 0.1 / 0.2) | 1.30864 / 1.30820 / 1.30785 |
| growth ODE, μ from **true CPL** Ω_DE(a) | **1.30919**  (0.08% from MGCAMB) |
| growth ODE, μ from ΛCDM Ω_DE(a) | 1.26310  (3.5% off — excluded) |

The 0.06% spread across a factor of 4 in k also confirms μ is scale-independent, as the DES
form requires.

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

## The w0–wa background

`w0`/`wa` are consumed by `set_mgparams`, **not** `set_cosmology`, and the keyword names are
`w0DE`/`waDE` — `set_mgparams(w0=..., wa=...)` raises
`TypeError: unexpected keyword argument 'w0'`. Because the generator wraps each sample in
`try/except`, a config using the wrong names does not crash the job; it silently fails
**every** sample and writes an empty `.npz`.

`DE_model=2` gives CPL (mgcamb.f90 L1928–1936):

- ρ_DE(a) ∝ a^(−3(1+w₀+wₐ)) · exp(3wₐ(a−1)),  w(a) = w₀ + (1−a)wₐ

and it modifies the **background**, not just the perturbations: `dtauda` takes
`grhov_t` from `MGCAMB_DarkEnergy` whenever `MG_flag /= 0` (equations_MG.f90 L21–27).
So H(z), χ(z), D_A(z) and the CMB all respond to w0/wa — which is why **all five** configs
sample them. Measured: w0=−0.8 moves H(z=0.5) from 89.08 → 93.76 and χ(1100) from
13874.7 → 13592.3 Mpc.

## Prior box and the early-DE guard

| parameter | range | notes |
|---|---|---|
| `mu0`, `sigma0` | [−2, 2] | DES μ–Σ amplitudes |
| `w0` → `w0DE` | [−2, −0.33] | w0 must stay negative; the old [−1, 1] both admitted w0 > 0 and excluded all phantom w0 < −1 |
| `wa` → `waDE` | [−3, 2] | |

Plus a `constraints:` cut evaluated **before** any CAMB call:

```yaml
constraints:
    - "w0 + wa < 0"
```

w0+wa ≥ 0 means dark energy dominates at early times; those models recollapse
("Universe stops expanding before today") or otherwise fail. Census over 120 prior-box
draws without the cut: 110 OK, 9 `CAMBError`, and **all 9 failures had w0+wa > +0.5**.
The guard removes ~17% of the box, so a job yields ~17% fewer usable samples — budget for
that when choosing `n_gridpoints`.

## Perturbation-solver failures: mu*gamma < 0

A large fraction of the (mu0, sigma0) box makes the MGCAMB perturbation solver fail with
`Error in Fortran called from calc_transfer: Dverk error -3`. This is not a numerical
accident. In the MG_flag=5 branch the conformal-time derivative of eta is

```
etadot = (term1 + ... + term5) / (2 fs),
fs = k^2 + 0.5 (2 Sigma - mu) (3 rho_c + 3 rho_b + 4 rho_g + 4 rho_nu + ...)
```
(equations_MG.f90 L566; the MG_flag=1 branch has the same structure at L428). Since
Sigma = mu(1+gamma)/2, the bracket **2 Sigma − mu is exactly mu*gamma**. When mu*gamma < 0
the two terms in `fs` have opposite signs and `fs` passes through zero at some k, so
`etadot` is genuinely singular there.

Both mu−1 and Sigma−1 carry the same factor f(a) = Omega_DE(a)/Omega_DE,0 ∈ (0, 1], so

```
2 Sigma - mu = 1 + (2 sigma0 - mu0) f(a)   >  0  for all a   <=>   mu0 - 2 sigma0 < 1
```

Measured (120 prior-box draws, mu0/sigma0 ∈ [−2,2]): samples with `mu0 - 2*sigma0 >= 1`
fail **97.6%** of the time (42 samples) — effectively deterministic. It is a *sufficient*
condition, not a complete one: the complementary region still fails 28.8%, so a second
failure mode exists, and the overall failure rate is ~57%.

### Background outputs must not pay this cost

`H(z)`, `chi(z)` and `D_A(z)` are background quantities and are computed with
`camb.get_background`, **not** `camb.get_results`. Verified: identical to 0 ulp on all
three, ~100x faster (21.9 s -> 0.22 s per sample), and it returns cleanly at mu*gamma < 0
points where `get_results` raises. This matters for `emulator_config_hz.yaml`, which
samples mu0/sigma0 for parameter-vector parity even though H(z) cannot depend on them:
under `get_results` those samples were failing at ~60% for no reason at all.

## Reproducibility of the Latin hypercube

`qmc.LatinHypercube` must be constructed with an explicit `seed=`. Since scipy 1.7 the
QMC engines carry their own `Generator`, so `np.random.seed(42)` does **not** reach them
(verified on scipy 1.17.1: three draws after a global seed gave three distinct hypercubes;
with `seed=42` they were identical). Because every esub job re-generates the full
hypercube and slices out its own rows, an unseeded engine means each job slices a
*different* hypercube — the union is then not a Latin hypercube at all, and the run cannot
be reproduced. Fixed in `generate_mgcamb_training_data.py:main`.

## Sources (verified June 2026)

- DES μ–Σ time template (μ=1+μ₀Ω_DE/Ω_DE,0, Σ=1+σ₀Ω_DE/Ω_DE,0) and γ=2Σ/μ−1: verified
  directly in our build's source, `local_packages/MGCamb/fortran/mgcamb.f90`
  (`MGCAMB_Mu` lines ~760–761, `MGCAMB_Gamma` lines ~1207–1210).
- μ, Σ definitions (Eqs. 5–7), QS α-function map (Eqs. 22–28), consistency relation:
  Pogosian & Silvestri 2016, arXiv:1606.05339.
- Flag/parametrization taxonomy (μ–γ / μ–Σ / Q–R / direct μ–Σ / reconstruction): MGCAMB
  methods paper arXiv:2305.05667 and the MGCAMB repository
  (github.com/sfu-cosmo/MGCAMB, MGCAMB_v4).
