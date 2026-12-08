# ============================================================================
# Blowing models: how outgassing through a face changes its convective
# coefficient. The model is a field of `ConvectiveBC` (default `NoBlowing()`),
# so the physics is declared where the surface is. Evaluation lives in
# `BoundaryConditions/blowing.jl`; this file holds the types, their constants and
# the gas-property data they need.
# ============================================================================

"""
	AbstractBlowingModel

A rule for the ratio `χ = h/h₀` of the convective coefficient with outflow to
the coefficient without it. Each `ConvectiveBC` carries one, and the surface
Newton applies it to the outward gas flux at that face at every iterate.
Concrete models: [`NoBlowing`](@ref), [`CouetteFilm`](@ref),
[`PropertyRatioFilm`](@ref), [`PoolingFilm`](@ref), [`FunctionBlowing`](@ref).
"""
abstract type AbstractBlowingModel end

# ----------------------------------------------------------------------------
# Gas property data
# ----------------------------------------------------------------------------

"""
	GasSpecies(name; M, c, k, μ = nothing, V_D = NaN, D = nothing, T_range = (200.0, 3000.0))

Transport and thermal properties of one gas, as the blowing models need them:
the free stream the face exchanges heat with (purge or ambient gas), or a
lumped description of the volatiles leaving the face.

# Arguments
- `name::Symbol`: identifier. A material component with the same name is
  treated as this gas (used to recognise purge gas venting from the pores).
- `M`: molar mass [kg/mol]
- `c`: heat capacity [J/(kg·K)] (number or property function of `T`)
- `k`: thermal conductivity [W/(m·K)] (number or property function of `T`)
- `μ = nothing`: dynamic viscosity [Pa·s]; `nothing` uses the Eucken estimate
  from `k`, `c` and `M` ([`eucken_viscosity`](@ref)). Only the mixing rule for
  the conductivity of a multi-species outflow reads it.
- `V_D = NaN`: Fuller diffusion volume [-] (Poling, Prausnitz and O'Connell
  Table 11-1), for the binary diffusivity into the free stream
  ([`fuller_diffusivity`](@ref)).
- `D = nothing`: binary diffusivity into the free stream [m²/s] (number or
  property function of `T`); overrides the Fuller estimate.
- `T_range = (200.0, 3000.0)`: temperature range [K] the property laws are
  valid on. The blowing models evaluate them at the surface-temperature
  iterate held inside this range, so a polynomial fit is never extrapolated
  by a wandering Newton iterate. `c` and `k` must be positive on it.

# Example
```julia
NITROGEN                       # shipped: NASA-7 cp, CFD-case k(T) and μ(T), V_D 18.5
mma = GasSpecies(:MMA; M = 0.1001, c = 1500.0, k = 0.03, V_D = 110.2)
```
"""
struct GasSpecies{Pc<:AbstractPropertyFunction,Pk<:AbstractPropertyFunction,Pμ,PD}
    name::Symbol
    molar_mass::Float64
    heat_capacity::Pc
    thermal_conductivity::Pk
    viscosity::Pμ
    diffusion_volume::Float64
    diffusivity::PD
    T_range::Tuple{Float64,Float64}
end

function GasSpecies(
    name::Symbol;
    M::Real,
    c,
    k,
    μ = nothing,
    V_D::Real = NaN,
    D = nothing,
    T_range::Tuple{<:Real,<:Real} = (200.0, 3000.0),
)
    isfinite(M) && M > 0 || throw(
        ArgumentError("GasSpecies :$name needs a positive molar mass M [kg/mol], got $M"),
    )
    isnan(V_D) ||
        V_D > 0 ||
        throw(
            ArgumentError("GasSpecies :$name diffusion volume must be positive, got $V_D"),
        )
    lo, hi = Float64(T_range[1]), Float64(T_range[2])
    isfinite(lo) && isfinite(hi) && 0 < lo < hi || throw(
        ArgumentError(
            "GasSpecies :$name T_range must be finite with 0 < T_lo < T_hi, got $T_range",
        ),
    )
    cp, kp = to_property(c), to_property(k)
    for (prop, what) in ((cp, "heat capacity"), (kp, "thermal conductivity"))
        for T in range(lo, hi, length = 61)
            v = prop(T)
            isfinite(v) && v > 0 || throw(
                ArgumentError(
                    "GasSpecies :$name: $what is $v at T = $T K; it must be positive on T_range = ($lo, $hi) K",
                ),
            )
        end
    end
    μp = μ === nothing ? nothing : to_property(μ)
    Dp = D === nothing ? nothing : to_property(D)
    return GasSpecies(name, Float64(M), cp, kp, μp, Float64(V_D), Dp, (lo, hi))
end

# The surface-temperature iterate held inside the species' property range.
@inline gas_property_temperature(gs::GasSpecies, T) =
    clamp(T, gs.T_range[1] + zero(T), gs.T_range[2] + zero(T))

"""
	nasa7_heat_capacity(a, M) -> PolynomialProperty
	nasa7_heat_capacity(a_low, a_high, M; T_common = 1000.0) -> CallableProperty

Heat capacity per unit mass [J/(kg·K)] from the NASA-7 polynomial coefficients
of `c_p/R = a₁ + a₂T + a₃T² + a₄T³ + a₅T⁴` (the first five of each set) and
the molar mass `M` [kg/mol]. With two sets, the low one applies below
`T_common` and the high one above it.
"""
function nasa7_heat_capacity(a::NTuple{5,<:Real}, M::Real)
    s = R_GAS / M
    return PolynomialProperty(ntuple(i -> Float64(a[i]) * s, 5))
end

function nasa7_heat_capacity(
    a_low::NTuple{5,<:Real},
    a_high::NTuple{5,<:Real},
    M::Real;
    T_common::Real = 1000.0,
)
    s = R_GAS / M
    lo = ntuple(i -> Float64(a_low[i]) * s, 5)
    hi = ntuple(i -> Float64(a_high[i]) * s, 5)
    Tc = Float64(T_common)
    return CallableProperty(T -> T < Tc ? evalpoly(T, lo) : evalpoly(T, hi))
end

"""
	eucken_viscosity(k, cp, M) -> μ

Eucken's relation between the conductivity and viscosity of a polyatomic gas,
`k = μ (c_p + 5R/(4M))`, solved for the viscosity [Pa·s]. `k` in W/(m·K),
`c_p` in J/(kg·K), `M` in kg/mol. Used where a species has no viscosity of
its own; the mixing rule for the outflow conductivity is the only consumer.
"""
@inline eucken_viscosity(k, cp, M) = k / (cp + 1.25 * R_GAS / M)

"""
	fuller_diffusivity(T, M_a, V_a, M_b, V_b; P = P_REF) -> D

Binary diffusion coefficient [m²/s] of gases `a` and `b` by the correlation of
Fuller, Schettler and Giddings (1966) in its original form,
`D = 10⁻³ T^1.75 √(1/M_a + 1/M_b) / (P (V_a^⅓ + V_b^⅓)²)` in cm²/s with `P` in
atm and molar masses in g/mol: the form the chamber CFD and its blowing
calculator use. Poling, Prausnitz and O'Connell's Eq. 11-4.4 restates it with
the constant 0.00143 and `P` in bar, 0.2 % lower. Here `M` is in kg/mol and `P`
in Pa.
"""
@inline function fuller_diffusivity(T, M_a, V_a, M_b, V_b; P = P_REF)
    Ma, Mb = 1e3 * M_a, 1e3 * M_b
    return 1e-7 * T^1.75 * sqrt(1 / Ma + 1 / Mb) / ((P / P_REF) * (cbrt(V_a) + cbrt(V_b))^2)
end

"""
	NITROGEN

Nitrogen as a free stream: NASA-7 heat capacity (Burcat's two sets, common
temperature 1000 K), conductivity and viscosity as 4th-order polynomials
fitted to NIST over 280–1250 K (the chamber CFD's nitrogen block), Fuller
diffusion volume 18.5. Property range 200–1250 K.
"""
const NITROGEN = GasSpecies(
    :N2;
    M = 0.028014,
    c = nasa7_heat_capacity(
        (3.53100528, -0.000123660988, -5.02999433e-07, 2.43530612e-09, -1.40881235e-12),
        (2.95257637, 1.39690040e-03, -4.92631603e-07, 7.86010195e-11, -4.60755204e-15),
        0.028014,
    ),
    k = PolynomialProperty((
        0.00025528103709,
        0.00010264086304,
        -6.7427534675e-08,
        3.9454196652e-11,
        -9.5578097215e-15,
    )),
    μ = PolynomialProperty((
        9.437486088e-07,
        6.9454771661e-08,
        -5.1584960289e-11,
        3.0001588211e-14,
        -7.2710794971e-18,
    )),
    V_D = 18.5,
    T_range = (200.0, 1250.0),
)

"""
	AIR

Dry air as one gas: one NASA-7 heat-capacity set (ideal-gas part) and the
conductivity and viscosity at 1 atm as 4th-order polynomials, fitted over
200–1250 K to CoolProp 8.1's reference air (equation of state
Lemmon-JPCRD-2000, transport Lemmon-IJT-2004 in CoolProp's source keys); fit
error at most 0.22 % (heat capacity), 0.14 % (conductivity) and 0.18 %
(viscosity). Fuller diffusion volume 19.7. Property range 200–1250 K.
"""
const AIR = GasSpecies(
    :AIR;
    M = 0.02896546,
    c = nasa7_heat_capacity(
        (
            3.66387865441,
            -1.4945800845e-03,
            3.88410952907e-06,
            -2.70943502592e-09,
            6.3144161132e-13,
        ),
        0.02896546,
    ),
    k = PolynomialProperty((
        -2.23491084405e-04,
        1.06253387897e-04,
        -7.07395484967e-08,
        4.34850895122e-11,
        -1.10869085871e-14,
    )),
    μ = PolynomialProperty((
        4.66447327346e-07,
        7.48761811804e-08,
        -5.89510852695e-11,
        3.61091426174e-14,
        -9.2121281386e-18,
    )),
    V_D = 19.7,
    T_range = (200.0, 1250.0),
)

"""
	OXYGEN

Oxygen as a free stream: the chamber CFD's oxygen block of the air-purge case
(one NASA-7 heat-capacity set; conductivity and viscosity as 4th-order
polynomials), within 0.6 % (heat capacity), 0.5 % (conductivity) and 0.8 %
(viscosity) of CoolProp 8.1's reference oxygen at 1 atm over 200–1250 K.
Fuller diffusion volume 16.3. Property range 200–1250 K.
"""
const OXYGEN = GasSpecies(
    :O2;
    M = 0.0319988,
    c = nasa7_heat_capacity(
        (
            3.5913962367,
            -1.5427119196e-03,
            6.0254562739e-06,
            -5.5297591473e-09,
            1.6515365355e-12,
        ),
        0.0319988,
    ),
    k = PolynomialProperty((
        -3.637310706e-04,
        1.028603077e-04,
        -5.225165524e-08,
        2.7429851208e-11,
        -6.1331804911e-15,
    )),
    μ = PolynomialProperty((
        7.2392271572e-07,
        8.0344065792e-08,
        -5.4610505831e-11,
        2.9286136751e-14,
        -6.6319586826e-18,
    )),
    V_D = 16.3,
    T_range = (200.0, 1250.0),
)

"""
	ARGON

Argon as a free stream: heat capacity 5/2 R per mole (a monatomic ideal gas),
conductivity and viscosity at 1 atm as 4th-order polynomials fitted over
200–1250 K to CoolProp 8.1's reference argon (transport Lemmon-IJT-2004), fit
error at most 0.11 %. Fuller diffusion volume 16.2. Property range 200–1250 K.
"""
const ARGON = GasSpecies(
    :Ar;
    M = 0.039948,
    c = nasa7_heat_capacity((2.5, 0.0, 0.0, 0.0, 0.0), 0.039948),
    k = PolynomialProperty((
        -3.12930514577e-04,
        7.35769138675e-05,
        -5.18046683881e-08,
        2.92442876211e-11,
        -7.1168062313e-15,
    )),
    μ = PolynomialProperty((
        -3.28852480389e-07,
        9.33766252549e-08,
        -6.53250355886e-11,
        3.70069255348e-14,
        -9.03663371126e-18,
    )),
    V_D = 16.2,
    T_range = (200.0, 1250.0),
)

"""
	CARBON_DIOXIDE

Carbon dioxide as a gas: one NASA-7 heat-capacity set (ideal-gas part) and the
conductivity and viscosity at 1 atm as 4th-order polynomials, fitted over
220–1250 K to CoolProp 8.1's reference carbon dioxide (equation of state
Span-JPCRD-1996, viscosity Laesecke-JPCRD-2017-CO2, conductivity
Huber-JPCRD-2016-CO2 in CoolProp's source keys); fit error at most 0.12 %
(heat capacity), 0.58 % (conductivity) and 0.25 % (viscosity). Fuller
diffusion volume 26.9. Property range 220–1250 K (the gas sublimes at 195 K at
1 atm).
"""
const CARBON_DIOXIDE = GasSpecies(
    :CO2;
    M = 0.0440098,
    c = nasa7_heat_capacity(
        (
            2.22898622377,
            9.96860883445e-03,
            -9.69976515017e-06,
            5.24613744144e-09,
            -1.21176526883e-12,
        ),
        0.0440098,
    ),
    k = PolynomialProperty((
        -1.76140515382e-03,
        4.03350421746e-05,
        9.76585026224e-08,
        -9.4412949994e-11,
        2.89053471956e-14,
    )),
    μ = PolynomialProperty((
        -9.5154275864e-07,
        5.871307702e-08,
        -1.8335151745e-11,
        -3.72638210889e-16,
        2.11750991485e-18,
    )),
    V_D = 26.9,
    T_range = (220.0, 1250.0),
)

"""
	WATER_VAPOUR

Water vapour: the chamber CFD's water block (the NASA-7 low-temperature set;
conductivity and viscosity as 4th-order polynomials), the gas data the blowing
models were checked against. Within 0.5 % of CoolProp 8.1's reference water at
1 atm from 400 to 1250 K; below the boiling point, as a dilute vapour, the
conductivity reads 6 % low and the viscosity 3 % high at 300 K. Fuller
diffusion volume 13.1. Property range 200–1250 K.
"""
const WATER_VAPOUR = GasSpecies(
    :H2O;
    M = 0.0180153,
    c = nasa7_heat_capacity(
        (
            3.9677872019,
            -0.00045567811047,
            2.674206457e-06,
            -1.5241823097e-09,
            3.0155465519e-13,
        ),
        0.0180153,
    ),
    k = PolynomialProperty((
        -0.010726753419,
        0.00010493612203,
        -6.3041297194e-08,
        1.011413797e-10,
        -3.6459810842e-14,
    )),
    μ = PolynomialProperty((
        7.606206286e-06,
        -1.8920862849e-08,
        1.1670130357e-10,
        -9.4505713056e-14,
        2.6753982374e-17,
    )),
    V_D = 13.1,
    T_range = (200.0, 1250.0),
)

# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

"""
	NoBlowing()

The coefficient is left alone whatever the outflow (`χ = 1`). The
`ConvectiveBC` default.
"""
struct NoBlowing <: AbstractBlowingModel end

"""
	CouetteFilm(λ = 0.5)

Film law with a fitted constant: `h = h₀ φ/(e^φ − 1)`,
`φ = 2λ ṁ″ c_p,g(T_s)/h₀`, with `ṁ″ c_p,g = Σ_g ṁ_g c_p,g(T_s)` the blowing
conductance of the gases leaving the face. `λ = 0.5` is the Couette film of
the classical theory (`φ = B = ṁ″ c_p,g/h₀`); a smaller `λ`, fitted to a
resolved flow for one gas, weakens the reduction at a given outflow and holds
only for that gas.
"""
struct CouetteFilm <: AbstractBlowingModel
    λ::Float64
    function CouetteFilm(λ::Real)
        isfinite(λ) && λ > 0 ||
            throw(ArgumentError("CouetteFilm: λ must be finite and > 0, got $λ"))
        return new(Float64(λ))
    end
end
CouetteFilm(; λ::Real = 0.5) = CouetteFilm(λ)

"""
	PropertyRatioFilm(free_stream; n_Γ = 0.6, volatiles = nothing)

Film law for any light gas, anchored on the Couette film of the free stream:

	h = h₀ φ/(e^φ − 1),  φ = (ṁ″ c_p,∞(T_s)/h₀) (Γ_∞/Γ_g)^n_Γ,  Γ = k/c_p

`c_p,∞`, `Γ_∞` are the free stream's at the surface temperature and `Γ_g` is
the leaving mixture's, its heat capacity weighted by mass fraction and its
conductivity by Wilke's rule over the species with outward flux. The gas
enters only through the property ratio, so no constant is refitted for a new
gas; `n_Γ = 0.6` is the exponent the chamber CFD gives on the ratio of `k/c_p`
(fitted 0.56 on the light gases and rounded), an empirical interpolation
between the free-stream film (`n_Γ = 0`) and a film of the volatiles alone
(`n_Γ = 1`). With `n_Γ = 0` this is the Couette film in the free-stream heat
capacity.

`volatiles` replaces the per-species mixture by one `GasSpecies` (a surrogate
with its own `c_p`, `k`, `M`), which is how a model whose gas components are
lumped pseudo-species states the volatile properties it was built with.

The light-gas branch (`ψ = 1`) of [`PoolingFilm`](@ref).
"""
struct PropertyRatioFilm{G<:GasSpecies,V<:Union{Nothing,GasSpecies}} <: AbstractBlowingModel
    free_stream::G
    volatiles::V
    n_Γ::Float64
end

function PropertyRatioFilm(free_stream::GasSpecies; n_Γ::Real = 0.6, volatiles = nothing)
    isfinite(n_Γ) && n_Γ >= 0 ||
        throw(ArgumentError("PropertyRatioFilm: n_Γ must be finite and ≥ 0, got $n_Γ"))
    return PropertyRatioFilm(free_stream, volatiles, Float64(n_Γ))
end

"""
	PoolingFilm(free_stream; n_Γ = 0.6, n_D = 0.6, g = 10.9e-3, ψ0 = 0.577, Λc = 0.383,
	            Λw = 0.102, volatiles = nothing, diffusion_volume = (;))

The film law of [`PropertyRatioFilm`](@ref) with a pooling factor `ψ` for gas
that is denser than the free stream at the face:

	h = h₀ φ/(e^{φ/ψ} − 1)

`ψ` is the share of the no-outflow exchange, of heat and of gas alike, that the
face keeps. It is close to 1 while the plume lifts the gas off the face and
falls to the floor `ψ0` when the gas pools, over a logistic in the face
buoyancy `Λ`:

	ψ = ψ0 + (1 − ψ0) / (1 + exp(−(Λ − Λc)/Λw))
	Λ = [1 − (M_face/T_s)(T_∞/M_∞)] / (1 − T_∞/T_s)

`Λ` is 1 for free-stream gas alone on the face, where the default constants
give `ψ = 0.999`, and 0 for face gas as dense as the incoming free stream.
`M_face` is the molar mass of the gas on the face. A face no hotter than the
free stream has no buoyancy to lose and keeps `ψ = 1`.

The face composition comes from a molar film balance (the molar concentration
times the binary diffusivity, `cD`, is fixed in an ideal gas at one
temperature and pressure). Where the face exchanges gas through a solved mass
film (an `AmbientGasBC` or `ConvectivePressureBC` with the default
`AnalogyFilm`), that film becomes this model's: one molar conductance

	G = ψ g s_v^{n_D} / M_∞,  N_j = x_j,s N_t + G β(N_t/G)(x_j,s − x_j,∞),  β(B) = B/(e^B − 1)

for every species, with `N_t` the net molar outflow, so the face composition,
and `ψ` from it, are solved with the surface balance. Otherwise each leaving
species is taken to cross the film on its own, through stagnant free-stream gas:

	x_i = z_i [1 − exp(−(ṁ″/(ψ g s_i^{n_D})) (M_∞/M_g))]

with `z_i = ω_i M_g/M_i` its molar share of the outflow, `ω_i` its mass share,
`M_g = 1/Σ ω_i/M_i` and `M_face = Σ x_i M_i + (1 − Σ x_i) M_∞`; `ψ` and the
face fractions are then solved together, and where two states are
self-consistent the mean of the two ratios is taken. For one volatile against
the free stream with no net free-stream flux the two forms are the same
equation.

- `g`: the gas-exchange conductance without outflow [kg/(m² s)], for a gas that
  diffuses as fast as heat and has the free stream's molar mass. It is a
  constant of the apparatus, as `h₀` is. The heat–mass analogy gives
  `h₀/c̄_p,∞`; the default 10.9 g/(m² s) was measured in the chamber CFD,
  where the insulation ring warms the purge gas at the face edge and so lowers
  the heat exchange without changing the gas exchange.
- `s_i = D_i,∞ (ρ c_p)_∞ / k_∞`: the binary diffusivity of the species into the
  free stream over the free stream's thermal diffusivity, both at `T_s` held
  inside the property ranges of the gases they read.
- `n_D = 0.6`: the exponent the chamber CFD measured on `s` (0.58, between the
  surface-renewal limit 1/2 and the Chilton–Colburn 2/3).
- `ψ0`, `Λc`, `Λw`: the switch, fitted to the chamber CFD; they belong to the
  apparatus flow, as `h₀` does. The defaults are the CAPA chamber's (nitrogen
  purge, 185 SLPM).

`volatiles` describes the outflow by one lumped `GasSpecies`: its properties
give `Γ_g`, its molar mass and diffusivity enter the face balance and `M_face`
for every gas component other than the free stream, whatever molar masses the
material carries for pore transport. Without it the gas components are the
species: `diffusion_volume` is a NamedTuple of Fuller diffusion volumes keyed by
component name, for the binary diffusivity of each component into the free
stream ([`fuller_diffusivity`](@ref)); a component without an entry uses the
package's Chapman–Enskog estimate from its molar mass. Lumped `volatiles` use
their own `D`, else their diffusion volume, else the same estimate.

On a solved film the one conductance is exact for a single volatile, lumped or
the material's only gas besides the free stream; several species with their
own diffusivities would each need their own conductance, which the film does
not carry, and are rejected there. The film also requires a reservoir of the
free-stream gas alone and a face whose only convective condition carries this
model: air is accepted as one tracked component with its own `GasSpecies` as
the free stream, not yet as separate nitrogen and oxygen.
"""
struct PoolingFilm{
    G<:GasSpecies,
    V<:Union{Nothing,GasSpecies},
    D<:NamedTuple{<:Any,<:Tuple{Vararg{Float64}}},
} <: AbstractBlowingModel
    free_stream::G
    volatiles::V
    n_Γ::Float64
    n_D::Float64
    g::Float64
    ψ0::Float64
    Λc::Float64
    Λw::Float64
    diffusion_volume::D
end

function PoolingFilm(
    free_stream::GasSpecies;
    n_Γ::Real = 0.6,
    n_D::Real = 0.6,
    g::Real = 10.9e-3,
    ψ0::Real = 0.577,
    Λc::Real = 0.383,
    Λw::Real = 0.102,
    volatiles = nothing,
    diffusion_volume = (;),
)
    isfinite(n_Γ) && n_Γ >= 0 ||
        throw(ArgumentError("PoolingFilm: n_Γ must be finite and ≥ 0, got $n_Γ"))
    isfinite(n_D) && n_D >= 0 ||
        throw(ArgumentError("PoolingFilm: n_D must be finite and ≥ 0, got $n_D"))
    isfinite(g) && g > 0 ||
        throw(ArgumentError("PoolingFilm: g must be finite and > 0 [kg/(m² s)], got $g"))
    isfinite(ψ0) && 0 < ψ0 < 1 ||
        throw(ArgumentError("PoolingFilm: ψ0 must lie in (0, 1), got $ψ0"))
    isfinite(Λc) || throw(ArgumentError("PoolingFilm: Λc must be finite, got $Λc"))
    isfinite(Λw) && Λw > 0 ||
        throw(ArgumentError("PoolingFilm: Λw must be finite and > 0, got $Λw"))
    all(v -> isfinite(v) && v > 0, values(diffusion_volume)) ||
        throw(ArgumentError("PoolingFilm: diffusion volumes must be finite and > 0"))
    volatiles === nothing ||
        max(free_stream.T_range[1], volatiles.T_range[1]) <
        min(free_stream.T_range[2], volatiles.T_range[2]) ||
        throw(
            ArgumentError(
                "PoolingFilm: the property ranges of the free stream and the volatiles must overlap",
            ),
        )
    Vnt = NamedTuple{keys(diffusion_volume)}(map(Float64, values(diffusion_volume)))
    return PoolingFilm(
        free_stream,
        volatiles,
        Float64(n_Γ),
        Float64(n_D),
        Float64(g),
        Float64(ψ0),
        Float64(Λc),
        Float64(Λw),
        Vnt,
    )
end

"""
	FunctionBlowing(f)

A user rule `χ = f(face, h, T_inf)`, where `face` is the
`BoundaryConditions.BlowingFace` at the current surface iterate (outward species
mass fluxes `face.ṁ`, surface temperature `face.T_s`, the `face.material`),
`h` the bare coefficient and `T_inf` the ambient temperature at this time.
`f` must return 1 at zero outflow, be smooth in its arguments and accept
`ForwardDiff.Dual` inputs (branch on `ForwardDiff.value` only).
"""
struct FunctionBlowing{F} <: AbstractBlowingModel
    f::F
end
