"""
Boundary condition type definitions.
"""

# ============================================================================
# Validation Helpers
# ============================================================================

"""
	validate_bc_params(; kwargs...)

Validate boundary condition parameters, as the BC constructors do.

# Supported validations
- `h`: Heat transfer coefficient must be non-negative
- `T`: Temperature must be positive (Kelvin)
- `ε`: Emissivity must be in [0, 1]
- `F`: View factor must be in [0, 1]
- `α`: Absorptivity must be in [0, 1]

Throws `ArgumentError` if validation fails.
"""
function validate_bc_params(;
    h::Union{Real,Nothing} = nothing,
    T::Union{Real,Nothing} = nothing,
    ε::Union{Real,Nothing} = nothing,
    F::Union{Real,Nothing} = nothing,
    α::Union{Real,Nothing} = nothing,
)

    if h !== nothing && h < 0
        throw(ArgumentError("Heat transfer coefficient h must be non-negative, got $h"))
    end
    if T !== nothing && T <= 0
        throw(ArgumentError("Temperature must be positive (in Kelvin), got $T"))
    end
    if ε !== nothing && (ε < 0 || ε > 1)
        throw(ArgumentError("Emissivity ε must be in [0, 1], got $ε"))
    end
    if F !== nothing && (F < 0 || F > 1)
        throw(ArgumentError("View factor F must be in [0, 1], got $F"))
    end
    if α !== nothing && (α < 0 || α > 1)
        throw(ArgumentError("Absorptivity α must be in [0, 1], got $α"))
    end
    return nothing
end

"""
	_get_scalar_value(param)

Extract a scalar value from a parameter for validation purposes.
Returns nothing if the parameter is a function (can't validate at construction time)
or if the parameter is nothing (meaning use material property at runtime).
"""
_get_scalar_value(::Nothing) = nothing
_get_scalar_value(param::Real) = Float64(param)
_get_scalar_value(param::Function) = nothing
_get_scalar_value(param::AbstractPropertyFunction) = nothing

# ============================================================================
# Thermal Boundary Conditions
# ============================================================================

"""
	AdiabaticBC <: AbstractThermalBC

Zero heat flux (perfectly insulated) boundary condition.
"""
struct AdiabaticBC <: AbstractThermalBC end

"""
	HeatFluxBC{F} <: AbstractThermalBC

Prescribed heat flux boundary condition: q" = flux(t) or constant.

# Fields
- `flux::F`: Heat flux [W/m²], positive into domain

# Example
```julia
bc = HeatFluxBC(50e3)                    # Constant 50 kW/m²
bc = HeatFluxBC(t -> 50e3 * (1 - exp(-t/10)))  # Time-varying
```
"""
struct HeatFluxBC{F} <: AbstractThermalBC
    flux::F  # q"(t) or constant, positive = into domain
end

"""
	ConvectiveBC{Fh,FT,BM} <: AbstractThermalBC

Convective heat transfer boundary condition: q" = h(T∞ - T_surface)

# Fields
- `h::Fh`: Heat transfer coefficient without outflow [W/(m²·K)]
- `T_inf::FT`: Ambient temperature [K]
- `blowing::BM`: how gas leaving through this face changes `h`, an
  `AbstractBlowingModel`. `NoBlowing()` (default) leaves `h` alone;
  `CouetteFilm()` is the classical film law; `PropertyRatioFilm` and
  `PoolingFilm` take the gas and the free stream into account. The face's
  outward gas flux is read from the mass balance at every surface iterate.

# Example
```julia
bc = ConvectiveBC(h=10.0, T_inf=300.0)
bc = ConvectiveBC(h=10.0, T_inf=t -> 300 + 0.1*t)  # Warming ambient
bc = ConvectiveBC(h=11.2, T_inf=360.0, blowing=PoolingFilm(NITROGEN))
```
"""
struct ConvectiveBC{Fh,FT,BM<:AbstractBlowingModel} <: AbstractThermalBC
    h::Fh                    # h(t) or constant
    T_inf::FT                # T∞(t) or constant
    blowing::BM              # blowing model
end

function ConvectiveBC(; h, T_inf, blowing::AbstractBlowingModel = NoBlowing())
    validate_bc_params(h = _get_scalar_value(h), T = _get_scalar_value(T_inf))
    return ConvectiveBC(h, T_inf, blowing)
end

"""
	RadiativeBC{Fε,FT,FF} <: AbstractThermalBC

Radiative exchange with gray surroundings at `T∞` over the fraction `F` of the
face's hemisphere. What it does depends on the `radiation_model` passed to
`solve()`:

- `SURFACE_ABSORPTION`: a flux in the surface energy balance,
  q" = ε σ (F T∞⁴ − T_surface⁴). The surface emits ε σ T_surface⁴ into its
  whole hemisphere whatever it faces, and receives ε σ T∞⁴ from the fraction F
  of it occupied by the surroundings. The flux is positive into the material
  when the irradiation exceeds the emission and negative (a re-radiation
  loss) once the surface is hot.
- `RADIATIVE_TRANSFER`: nothing in the surface energy balance. The
  surroundings' F σ T∞⁴ is diffuse radiation arriving at the face, which
  crosses into the solid at the emissivity of the cell beside it, and the
  solid's own emission leaves through the same face from the radiation rows.
  `ε` must be `nothing`: the face transmits its cell's emissivity in both
  directions. On the back of a transfer column the condition makes it an open
  gray face.

# Fields
- `ε::Fε`: Surface emissivity [-], range 0-1 (`SURFACE_ABSORPTION` only). Can be:
  - `nothing` (default): Use effective emissivity from material properties (ε_eff = Σⱼ vⱼ εⱼ),
	which tracks composition changes.
  - A constant value (e.g., 0.9)
  - A temperature-dependent function (e.g., T -> 0.85 + 0.1*(T-300)/700)
  Typical values:
  - Polymers: 0.85 - 0.95
  - Char/carbon: 0.90 - 0.98
  - Polished metals: 0.02 - 0.10
  - Oxidized metals: 0.40 - 0.80
- `T_inf::FT`: Ambient/surroundings temperature [K]. Can be constant or time-dependent.
- `F::FF`: View factor [-] from the surface to the surroundings at `T_inf`,
  range 0-1, default 1.0. It scales the irradiation received from them only,
  never the surface's own emission. Use `F < 1` when the rest of the
  hemisphere is taken up by a source whose irradiation is supplied
  separately (a heater through `RadiativeFluxBC`, with its own view factor
  folded into that flux). A cone flux set with a water-cooled gauge already
  carries the heater's geometry, so a cone calorimeter is modelled with
  `F = 1`.

# Example
```julia
# Use effective emissivity from material (default)
bc = RadiativeBC(T_inf=300.0)

# Override with fixed emissivity
bc = RadiativeBC(ε=0.9, T_inf=300.0)

# Surroundings over 40 % of the hemisphere; the heater filling the other
# 60 % is supplied through a RadiativeFluxBC
bc = RadiativeBC(T_inf=300.0, F=0.4)

# Temperature-dependent emissivity (e.g., char formation)
bc = RadiativeBC(ε=T -> 0.85 + 0.1*(T-300)/700, T_inf=300.0)
```

# Note
When ε=nothing (default), the effective emissivity is computed as the volume-weighted
average of component emissivities: ε_eff = Σⱼ vⱼ εⱼ. This automatically tracks the
change in surface properties as material decomposes (e.g., polymer → char).
"""
struct RadiativeBC{Fε,FT,FF} <: AbstractThermalBC
    ε::Fε           # nothing = use effective, or ε(T), or constant
    T_inf::FT       # T∞(t) or constant
    F::FF           # View factor to the surroundings (0-1), default 1.0
end

function RadiativeBC(; ε = nothing, T_inf, F = 1.0)
    validate_bc_params(
        ε = _get_scalar_value(ε),
        T = _get_scalar_value(T_inf),
        F = _get_scalar_value(F),
    )
    return RadiativeBC(ε, T_inf, F)
end

"""
	DirichletThermalBC{FT} <: AbstractThermalBC

Prescribed temperature boundary condition: T = T_bc

# Fields
- `T::FT`: Boundary temperature [K]
"""
struct DirichletThermalBC{FT} <: AbstractThermalBC
    T::FT
end

"""
	CombinedThermalBC{BCs<:Tuple} <: AbstractThermalBC

Combined thermal boundary condition (sum of multiple BCs).

# Fields
- `bcs::BCs`: Tuple of boundary conditions

# Example
```julia
bc = HeatFluxBC(50e3) + RadiativeBC(ε=0.9, T_inf=300.0) + ConvectiveBC(h=10.0, T_inf=300.0)
```
"""
struct CombinedThermalBC{BCs<:Tuple} <: AbstractThermalBC
    bcs::BCs
end

# Combine BCs with + operator
Base.:+(bc1::AbstractThermalBC, bc2::AbstractThermalBC) = CombinedThermalBC((bc1, bc2))
Base.:+(cbc::CombinedThermalBC, bc::AbstractThermalBC) = CombinedThermalBC((cbc.bcs..., bc))
Base.:+(bc::AbstractThermalBC, cbc::CombinedThermalBC) = CombinedThermalBC((bc, cbc.bcs...))
# Disambiguate cbc + cbc (both prepend and append methods would otherwise match).
Base.:+(cbc1::CombinedThermalBC, cbc2::CombinedThermalBC) =
    CombinedThermalBC((cbc1.bcs..., cbc2.bcs...))

"""
	AngularDistribution

How the radiation of a [`RadiativeFluxBC`](@ref) arrives at its face:
[`Diffuse`](@ref), [`Collimated`](@ref) or [`Cone`](@ref). It sets where the
radiation is absorbed under `RADIATIVE_TRANSFER` and has no effect under
`SURFACE_ABSORPTION`.
"""
abstract type AngularDistribution end

"""
	Diffuse()

Radiation arriving equally from every direction of the hemisphere above the
face. Under `RADIATIVE_TRANSFER` it crosses the face at the emissivity of the
cell beside it and travels on as hemispherical flux.
"""
struct Diffuse <: AngularDistribution end

"""
	Collimated()

Radiation arriving along the face normal, as one beam.
"""
struct Collimated <: AngularDistribution end

"""
	Cone(θ₁, θ₂; directions = 3)

Radiation of uniform intensity arriving between the polar angles `θ₁` and
`θ₂` from the face normal [rad], `0 ≤ θ₁ < θ₂ ≤ π/2`: the view of a heater
ring from the sample. It travels as `directions` beams, at the Gauss–Legendre
nodes of the direction cosine `μ` over `[cos θ₂, cos θ₁]`, each carrying the
share of the flux that its weight times its `μ` gives. A cone so narrow that
`cos θ₂` and `cos θ₁` round to the same `Float64` is refused: it is a beam
along one direction, which [`Collimated`](@ref) describes at the normal.

# Example
```julia
Cone(deg2rad(20), deg2rad(73))   # a cone heater seen from the sample
```
"""
struct Cone <: AngularDistribution
    θ₁::Float64
    θ₂::Float64
    directions::Int
    function Cone(θ₁::Real, θ₂::Real, directions::Integer)
        0 <= θ₁ < θ₂ <= π / 2 || throw(
            ArgumentError("a cone needs 0 ≤ θ₁ < θ₂ ≤ π/2 [rad], got θ₁ = $θ₁, θ₂ = $θ₂"),
        )
        directions >= 1 ||
            throw(ArgumentError("a cone needs at least one direction, got $directions"))
        cos(θ₂) < cos(θ₁) || throw(
            ArgumentError(
                "the cone between θ₁ = $θ₁ and θ₂ = $θ₂ [rad] is narrower than the " *
                "resolution of their cosines, cos θ₁ = cos θ₂ = $(cos(θ₁)): " *
                "describe a single direction at the normal with Collimated()",
            ),
        )
        return new(θ₁, θ₂, directions)
    end
end

Cone(θ₁::Real, θ₂::Real; directions::Integer = 3) = Cone(θ₁, θ₂, directions)

"""
	RadiativeFluxBC{F,A,D} <: AbstractThermalBC

External radiative heat source (e.g., cone heater, furnace, radiant panel).

This BC represents incident radiation from an external source. Unlike `HeatFluxBC`
which applies flux directly at the surface, `RadiativeFluxBC` accounts for:
1. Surface absorptivity: fraction (absorptivity) enters material, rest is reflected
2. Radiation distribution: controlled by `radiation_model` parameter in `solve()`

Where the absorbed radiation goes depends on the `radiation_model` passed to
`solve()`:
- `SURFACE_ABSORPTION`: `absorptivity × flux` is absorbed at the exposed face,
  through the surface energy balance (opaque materials), whatever the
  `distribution`
- `RADIATIVE_TRANSFER`: the radiation crosses the face and is absorbed in depth.
  [`Diffuse`](@ref) radiation crosses the exposed face at the emissivity of the
  exposed cell, so it takes no `absorptivity`; [`Collimated`](@ref) and
  [`Cone`](@ref) radiation enters as beams at the absorptivity. Beams arrive
  at one end of a line only, the column's entry.

# Fields
- `flux::F`: Incident radiative flux [W/m²] (constant or time-dependent)
- `absorptivity::A`: Surface absorptivity (0-1). Can be:
  - `nothing` (default): Use the material's effective surface absorptivity
	`a_eff = Σⱼ vⱼ aⱼ`, where `aⱼ` is the component's `absorptivity` keyword
	when set and its emissivity `εⱼ(T)` otherwise. With no component
	absorptivity set this is Kirchhoff's law, `a_eff = ε_eff`; setting one
	decouples the absorbed heater flux from the temperature-dependent
	emission (see `SolidComponent`).
  - A constant value (e.g., 0.9)
  - A time-dependent function (e.g., t -> 0.9 + 0.05*t/100)
- `distribution::D`: how the radiation arrives, an [`AngularDistribution`](@ref):
  `Diffuse()` (default), `Collimated()` or `Cone(θ₁, θ₂)`.

# Example
```julia
# Use the material's surface absorptivity (ε_eff by default)
bc = RadiativeFluxBC(25e3)

# Override with fixed absorptivity
bc = RadiativeFluxBC(50e3, absorptivity=0.9)

# Time-varying flux with dynamic absorptivity
bc = RadiativeFluxBC(t -> 25e3 * (1 - exp(-t/10)))

# A cone heater, absorbed in depth under RADIATIVE_TRANSFER
bc = RadiativeFluxBC(25e3; distribution = Cone(deg2rad(20), deg2rad(73)))
```

# Note
When absorptivity=nothing (default), the material's mixture surface absorptivity
`a_eff` is used — identical to the effective emissivity (Kirchhoff's law) unless a
component carries its own `absorptivity`. Either way it automatically tracks
composition and temperature changes as material decomposes.

Do NOT combine `RadiativeFluxBC` with `HeatFluxBC` for the same radiation source -
this would double-count the energy input.
"""
struct RadiativeFluxBC{F,A,D<:AngularDistribution} <: AbstractThermalBC
    flux::F           # Incident radiative flux [W/m²]
    absorptivity::A   # nothing = use effective, or constant, or function
    distribution::D   # how the radiation arrives at the face
end

function RadiativeFluxBC(
    flux;
    absorptivity = nothing,
    distribution::AngularDistribution = Diffuse(),
)
    validate_bc_params(α = _get_scalar_value(absorptivity))
    return RadiativeFluxBC(flux, absorptivity, distribution)
end

# ============================================================================
# Mass Boundary Conditions
# ============================================================================

"""
	ImpermeableBC <: AbstractMassBC

Zero mass flux (impermeable) boundary condition.
"""
struct ImpermeableBC <: AbstractMassBC end

include("gas_boundaries.jl")

# ============================================================================
# Type-Stable Boundary Condition Set
# ============================================================================

"""
	BoundaryConditionSet{TT <: NamedTuple, MT <: NamedTuple}

Type-stable, **tag-keyed** container for boundary conditions: each boundary
tag it names maps to one `AbstractThermalBC` and one `AbstractMassBC`.
Internal storage is a typed `NamedTuple` per BC kind, so symbol lookup
compiles to a direct field read and the residual specializes statically. A
boundary tag of the mesh that the set does not name is adiabatic and
impermeable ([`thermal_condition`](@ref), [`mass_condition`](@ref)).

# Fields
- `thermal::TT`: `NamedTuple{tags, Tuple{<: AbstractThermalBC, ...}}`
- `mass::MT`: `NamedTuple{tags, Tuple{<: AbstractMassBC, ...}}`
- `symmetry::Vector{Symbol}`: the tags of the planes the solution is even
  across (see the keyword constructor)

# Example
```julia
bc_set = BoundaryConditionSet(
	thermal = (top    = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300),
	           bottom = AdiabaticBC()),
	mass    = (top    = AmbientGasBC(GasReservoir(P=0., T=300.)),),
)
```

A named condition is a field of its kind (`bc_set.thermal.top`); the
condition of any tag, named or not, is `thermal_condition(bc_set, tag)` and
`mass_condition(bc_set, tag)`.
"""
struct BoundaryConditionSet{TT<:NamedTuple,MT<:NamedTuple}
    thermal::TT
    mass::MT
    symmetry::Vector{Symbol}
end

BoundaryConditionSet(thermal::NamedTuple, mass::NamedTuple) =
    BoundaryConditionSet(thermal, mass, Symbol[])

"""
	BoundaryConditionSet(; thermal::NamedTuple = (;), mass::NamedTuple = (;),
	                     symmetry = ())

The conditions by boundary tag: each kind (`thermal`, `mass`) takes a
NamedTuple of `tag = BC` entries. The set holds exactly the tags it names.

`symmetry` names the boundary tags of planes the solution is even across, a
half domain's mid-plane for one: such a tag is adiabatic and impermeable and
takes no condition of either kind, and on a mesh of two or three dimensions
each of its cells' gradient fits takes its mirror neighbour's datum across
it, so the half domain's rows are the full domain's. Under a material's
orientation its faces' normals must be principal directions of the frame
there, for every group of axes that share a conductivity law, and of the
cells' conductivity tensors at the start (`setup` refuses the problem
otherwise). On a moving mesh the normal component of its nodes'
velocity is held at zero under every closure, a prescribed mesh velocity
included, so the plane stays in place: its faces must be normal to one
coordinate axis. On a line a symmetry tag is an adiabatic, impermeable tag,
as one the set does not name.
"""
function BoundaryConditionSet(;
    thermal::NamedTuple = (;),
    mass::NamedTuple = (;),
    symmetry = (),
)
    # Validate that thermal and mass payloads are AbstractThermalBC / AbstractMassBC
    # at every tag — fail loudly if a user passes the wrong BC kind to the wrong slot.
    for (tag, bc) in pairs(thermal)
        bc isa AbstractThermalBC || throw(
            ArgumentError("thermal[$tag] must be an AbstractThermalBC, got $(typeof(bc))"),
        )
    end
    for (tag, bc) in pairs(mass)
        bc isa AbstractMassBC ||
            throw(ArgumentError("mass[$tag] must be an AbstractMassBC, got $(typeof(bc))"))
    end
    tags = Symbol[]
    for tag in (symmetry isa Symbol ? (symmetry,) : symmetry)
        tag isa Symbol ||
            throw(ArgumentError("a symmetry tag is a Symbol, got $(repr(tag))"))
        (haskey(thermal, tag) || haskey(mass, tag)) && throw(
            ArgumentError(
                "the symmetry tag :$tag takes no condition: a symmetry plane is " *
                "adiabatic and impermeable",
            ),
        )
        tag in tags || push!(tags, tag)
    end
    BoundaryConditionSet(thermal, mass, tags)
end

"""
	thermal_condition(bc_set, tag) -> AbstractThermalBC

The thermal condition of the boundary tag `tag`: the one `bc_set` names, an
`AdiabaticBC()` when it names none.
"""
thermal_condition(set::BoundaryConditionSet, tag::Symbol) =
    get(set.thermal, tag, AdiabaticBC())

"""
	mass_condition(bc_set, tag) -> AbstractMassBC

The mass condition of the boundary tag `tag`: the one `bc_set` names, an
`ImpermeableBC()` when it names none.
"""
mass_condition(set::BoundaryConditionSet, tag::Symbol) = get(set.mass, tag, ImpermeableBC())

"""
	check_condition_tags(bc_set, tags)

Throw an `ArgumentError` naming every tag of `bc_set`, of either kind or of
symmetry, that is not in `tags`, the boundary tags of the mesh the conditions
apply to.
"""
function check_condition_tags(set::BoundaryConditionSet, tags)
    unknown = Symbol[
        t for t in union(keys(set.thermal), keys(set.mass), set.symmetry) if !(t in tags)
    ]
    isempty(unknown) || throw(
        ArgumentError(
            "the boundary conditions name " *
            join((":$t" for t in unknown), ", ") *
            ", which the mesh does not have as boundary tags (mesh tags: " *
            join((":$t" for t in tags), ", ") *
            ")",
        ),
    )
    return nothing
end

# ============================================================================
# Time Dependence
# ============================================================================

_any_function(parameters...) = any(x -> x isa Union{Function,AtFace}, parameters)

"""
	reads_time(bc) -> Bool

Whether a boundary condition, or a [`BoundaryConditionSet`](@ref), can read the
time: whether a parameter the residual evaluates at the time is a function or
an [`AtFace`](@ref). A function of the temperature, as `RadiativeBC`'s `ε`, a
film's conductance and a hydraulic resistance may be, does not count; an
[`AtFace`](@ref) in their place does. A condition with no method of its own is
taken to read it.
"""
reads_time(::Union{AbstractThermalBC,AbstractMassBC}) = true
reads_time(::Union{AdiabaticBC,ImpermeableBC}) = false
reads_time(bc::HeatFluxBC) = _any_function(bc.flux)
reads_time(bc::ConvectiveBC) = _any_function(bc.h, bc.T_inf)
reads_time(bc::RadiativeBC) = _any_function(bc.T_inf, bc.F) || bc.ε isa AtFace
reads_time(bc::DirichletThermalBC) = _any_function(bc.T)
reads_time(bc::RadiativeFluxBC) = _any_function(bc.flux, bc.absorptivity)
reads_time(bc::CombinedThermalBC) = any(reads_time, bc.bcs)
reads_time(res::GasReservoir) = _any_function(res.P, res.T, res.mole_fractions)
reads_time(bc::AmbientGasBC) = reads_time(bc.reservoir) || face_dependent(bc.film)
reads_time(bc::ConvectivePressureBC) =
    reads_time(bc.reservoir) || bc.resistance isa AtFace || face_dependent(bc.film)
reads_time(bc::NeumannPressureBC) = _any_function(bc.gradient, bc.T, bc.mole_fractions)
reads_time(bc::MassFluxBC) =
    _any_function(bc.fluxes...) || _any_function(bc.inflow_temperature...)
reads_time(set::BoundaryConditionSet) =
    any(reads_time, values(set.thermal)) || any(reads_time, values(set.mass))
