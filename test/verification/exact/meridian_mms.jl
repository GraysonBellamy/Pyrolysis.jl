# =============================================================================
# Manufactured solutions on a moving meridian section
# =============================================================================
#
# The meridian section of a solid cylinder from its axis, x = (r, z), radius
# R₀ and height H₀ = 1 cm at the start, on a mesh that moves. Two families:
#
# - `InertMeridian`: two inert solids of different ρ, c and k at rest, the
#   mesh moved over them by a prescribed velocity w(x, t). Every inventory
#   crosses the faces at the mesh-relative velocity, so the sources are the
#   Eulerian ones,
#
#     S_ξ = ∂tξ,   S_T = ∂tT + (∇·q)/(ρc),   q = −k(ξ, T) ∇T.
#
# - `ReactingMeridian`: a solid that turns to gas, solid → gas at the rate
#   ω = K(T) ξ_s, and moves the mesh along its columns. The strain rate
#   θ = −ω/ρ_s is posed first, so that its integral along the columns, the
#   velocity w, is known in closed form and the outline stays straight; the
#   solid's concentration follows from the kinetics, ξ_s = −ρ_s θ/K(T). The
#   mesh is the solid, nothing crosses its faces, and the sources are those
#   of the frame that moves with it,
#
#     S_ξ = ∂tξ + w·∇ξ + ξ θ − ω̇,   S_T = ∂tT + w·∇T + (∇·q + h ω)/(ρc).
#
# In cylindrical coordinates ∇·q = ∂q_r/∂r + q_r/r + ∂q_z/∂z. The derivatives
# are nested ForwardDiff on the fields; the conductivity, the heat capacities
# and the reaction rate are the package's laws. The sources are evaluated at
# the cells' centroids where they are at the time, never on the axis.

using LinearAlgebra: dot, tr
using Pyrolysis.StaticArrays: SVector

# The section's radius and height at the start [m].
const MERIDIAN_MMS_R, MERIDIAN_MMS_H = 0.01, 0.01

# ----------------------------------------------------------------------------
# The fields
# ----------------------------------------------------------------------------

"""
The part `A cos(a πr/R₀) cos(b πz/(2H₀) + φ)` of a manufactured field that
varies over the section: `a` and `b`, each 0 or 1, say along which axes.
"""
struct MeridianProfile
    A::Float64
    a::Float64
    b::Float64
    φ::Float64
end
(p::MeridianProfile)(x) =
    p.A *
    cos(p.a * π * x[1] / MERIDIAN_MMS_R) *
    cos(p.b * π * x[2] / (2 * MERIDIAN_MMS_H) + p.φ)

abstract type MeridianMMS end

"""
    InertMeridian(motion, T, ξ, material)

Two inert solids at rest under the mesh velocity `motion` (`:general`,
`:axial`, `:radial` or `:stretch`), with the temperature
`500 + T(x) (1 + 0.3 sin 0.4t)` K and the concentrations
`400 (1 + ξ[1](x) e^(−0.05t))` and `600 (1 + ξ[2](x) (1 + 0.2 sin 0.3t))` kg/m³.
"""
struct InertMeridian{M} <: MeridianMMS
    motion::Symbol
    T::MeridianProfile
    ξ::NTuple{2,MeridianProfile}
    material::M
end

"""
    ReactingMeridian(columns, T, gas, material)

A solid that turns to gas and moves the mesh along its columns, which run
along the axis `columns` (1 the radius, 2 the height), with the temperature
`600 + T(x) (1 + 0.3 sin 0.4t)` K, the solid's concentration of the posed strain
rate and the gas's `20 (1 + gas(x))` kg/m³.
"""
struct ReactingMeridian{M} <: MeridianMMS
    columns::Int
    T::MeridianProfile
    gas::MeridianProfile
    material::M
end

"The manufactured temperature [K] at `x` and `t`."
meridian_mms_T(s::InertMeridian, x, t) = 500.0 + s.T(x) * (1 + 0.3 * sin(0.4 * t))
meridian_mms_T(s::ReactingMeridian, x, t) = 600.0 + s.T(x) * (1 + 0.3 * sin(0.4 * t))

"The manufactured concentrations [kg/m³] of the two components at `x` and `t`."
meridian_mms_ξ(s::InertMeridian, x, t) = SVector(
    400.0 * (1 + s.ξ[1](x) * exp(-0.05 * t)),
    600.0 * (1 + s.ξ[2](x) * (1 + 0.2 * sin(0.3 * t))),
)
function meridian_mms_ξ(s::ReactingMeridian, x, t)
    solid, reaction = s.material.components[1], s.material.reactions[1]
    T = meridian_mms_T(s, x, t)
    K = reaction.A * exp(-reaction.E / (Pyrolysis.Materials.R_GAS * T))
    return SVector(
        -solid.density(T) * meridian_mms_strain_rate(s, x, t) / K,
        20.0 * (1 + s.gas(x)),
    )
end

# ----------------------------------------------------------------------------
# The motions
# ----------------------------------------------------------------------------

# Under a prescribed motion a side of the outline shrinks by the share
# `share (1 − cos(2πt/20))` of its length at the start, and the interior swirls
# at the speed `_MERIDIAN_SWIRL` [m/s] times a pulse in time.
const _MERIDIAN_SWIRL = 1.5e-4
_meridian_pulse(t) = 1 + 0.5 * sin(0.7 * t)
_meridian_ratio(share, t) = 1 - share * (1 - cos(2π * t / 20))
_meridian_rate(share, t) = -share * (2π / 20) * sin(2π * t / 20) / _meridian_ratio(share, t)
const _MERIDIAN_SHARE_R, _MERIDIAN_SHARE_H = 0.10, 0.15

# The posed strain rate's uniform part and its amplitude over the section [1/s].
const _MERIDIAN_θ, _MERIDIAN_Δθ = 0.04, 0.015

"""
    meridian_mms_outline(s, t) -> (R, H)

The radius and the height [m] of the section at the time `t`.
"""
function meridian_mms_outline(s::InertMeridian, t)
    if s.motion === :stretch
        P = t + 0.5 / 0.7 * (1 - cos(0.7 * t))     # the pulse's integral from 0
        return MERIDIAN_MMS_R * exp(-0.02 * P), MERIDIAN_MMS_H * exp(-0.03 * P)
    end
    R̂ = s.motion === :axial ? one(t) : _meridian_ratio(_MERIDIAN_SHARE_R, t)
    Ĥ = s.motion === :radial ? one(t) : _meridian_ratio(_MERIDIAN_SHARE_H, t)
    return MERIDIAN_MMS_R * R̂, MERIDIAN_MMS_H * Ĥ
end
function meridian_mms_outline(s::ReactingMeridian, t)
    s.columns == 2 && return MERIDIAN_MMS_R * one(t), MERIDIAN_MMS_H * exp(-_MERIDIAN_θ * t)
    return MERIDIAN_MMS_R * exp(-_MERIDIAN_θ * t / 2), MERIDIAN_MMS_H * one(t)
end

"""
    meridian_mms_velocity(s, x, t) -> SVector{2}

The mesh velocity [m/s] at `x` and `t`. For inert solids, with `R(t)` and
`H(t)` the outline, `p(t)` the pulse and `v` the swirl's speed:

- `:general`: `(Ṙ/R r + v p r/R sin(πr/R) cos(πz/H), Ḣ/H z − v p cos(πr/(2R)) sin(πz/H))`;
- `:axial`: `(0, Ḣ/H z − v p cos(πr/R₀) sin(πz/H))`;
- `:radial`: `(Ṙ/R r + v p r/R sin(πr/R) cos(πz/H₀), 0)`;
- `:stretch`: `−p (0.02 r, 0.03 z)`, under which rectangles stay rectangles
  and the relative velocity reverses at no face.

For the reacting solid, the integral of [`meridian_mms_strain_rate`](@ref)
along the columns:

- along the height: `(0, −[a z + b cos(πr/R₀) (H/π) sin(πz/H)])`;
- along the radius: `(−[a r/2 + b r (1 − r²/R²) cos(πz/H₀)], 0)`.
"""
function meridian_mms_velocity(s::InertMeridian, x, t)
    r, z = x
    p = _meridian_pulse(t)
    s.motion === :stretch && return SVector(-0.02 * p * r, -0.03 * p * z)
    R, H = meridian_mms_outline(s, t)
    v = _MERIDIAN_SWIRL * p
    if s.motion === :axial
        w = _meridian_rate(_MERIDIAN_SHARE_H, t) * z - v * cos(π * r / R) * sin(π * z / H)
        return SVector(zero(w), w)
    end
    w =
        _meridian_rate(_MERIDIAN_SHARE_R, t) * r +
        v * r / R * sin(π * r / R) * cos(π * z / H)
    s.motion === :radial && return SVector(w, zero(w))
    return SVector(
        w,
        _meridian_rate(_MERIDIAN_SHARE_H, t) * z - v * cos(π * r / (2R)) * sin(π * z / H),
    )
end
function meridian_mms_velocity(s::ReactingMeridian, x, t)
    r, z = x
    a, b = _MERIDIAN_θ, _MERIDIAN_Δθ
    R, H = meridian_mms_outline(s, t)
    if s.columns == 2
        w = -(a * z + b * cos(π * r / R) * H / π * sin(π * z / H))
        return SVector(zero(w), w)
    end
    w = -(a * r / 2 + b * r * (1 - r^2 / R^2) * cos(π * z / H))
    return SVector(w, zero(w))
end

"""
    meridian_mms_strain_rate(s::ReactingMeridian, x, t)

The posed strain rate θ [1/s], the divergence of the velocity: along the
height `−[a + b cos(πr/R₀) cos(πz/H(t))]`, along the radius
`−[a + b (2 − 4r²/R(t)²) cos(πz/H₀)]`.
"""
function meridian_mms_strain_rate(s::ReactingMeridian, x, t)
    r, z = x
    R, H = meridian_mms_outline(s, t)
    across = s.columns == 2 ? cos(π * r / R) : 2 - 4 * r^2 / R^2
    return -(_MERIDIAN_θ + _MERIDIAN_Δθ * across * cos(π * z / H))
end

"""
    meridian_mms_nodes(s, positions, t) -> Vector{SVector{2,Float64}}

Where the nodes that start at `positions` are at the time `t`: their
trajectories `dx/dt = w(x, t)` integrated from the closed-form velocity at
tolerances near round-off.
"""
function meridian_mms_nodes(s::MeridianMMS, positions, t)
    function rate!(du, u, p, τ)
        for k = 1:2:length(u)
            du[k], du[k+1] = meridian_mms_velocity(s, SVector(u[k], u[k+1]), τ)
        end
        return nothing
    end
    u = OrdinaryDiffEq.solve(
        OrdinaryDiffEq.ODEProblem(
            rate!,
            collect(Float64, reduce(vcat, positions)),
            (0.0, t),
        ),
        OrdinaryDiffEq.Vern9();
        abstol = 1e-14,
        reltol = 1e-14,
        save_everystep = false,
    ).u[end]
    return [SVector(u[k], u[k+1]) for k = 1:2:length(u)]
end

# ----------------------------------------------------------------------------
# The sources
# ----------------------------------------------------------------------------

"The conductive flux −k(ξ, T) ∇T [W/m²] of the manufactured fields at `x` and `t`."
function meridian_mms_heat_flux(s::MeridianMMS, x, t)
    k = Properties.effective_conductivity(
        Tuple(meridian_mms_ξ(s, x, t)),
        meridian_mms_T(s, x, t),
        s.material,
    )
    return -k * ForwardDiff.gradient(y -> meridian_mms_T(s, y, t), x)
end

# ∇·q = ∂q_r/∂r + q_r/r + ∂q_z/∂z.
_meridian_divergence(s, x, t) =
    tr(ForwardDiff.jacobian(y -> meridian_mms_heat_flux(s, y, t), x)) +
    meridian_mms_heat_flux(s, x, t)[1] / x[1]

_meridian_heat_capacity(s, ξ, T) =
    ξ[1] * s.material.components[1].heat_capacity(T) +
    ξ[2] * s.material.components[2].heat_capacity(T)

# The rate of the reaction [kg/(m³·s)], by the package's rate law.
_meridian_reaction_rate(s, ξ, T) = Physics.reaction_rate(
    s.material.reactions[1],
    Tuple(ξ),
    T;
    limiter = s.material.depletion_limiter,
)

"The species sources [kg/(m³·s)] that make the manufactured fields exact."
meridian_mms_mass_source(s::InertMeridian, x, t) =
    ForwardDiff.derivative(τ -> meridian_mms_ξ(s, x, τ), t)
function meridian_mms_mass_source(s::ReactingMeridian, x, t)
    ξ = meridian_mms_ξ(s, x, t)
    ω = _meridian_reaction_rate(s, ξ, meridian_mms_T(s, x, t))
    ∇ξ = ForwardDiff.jacobian(y -> meridian_mms_ξ(s, y, t), x)
    return ForwardDiff.derivative(τ -> meridian_mms_ξ(s, x, τ), t) +
           ∇ξ * meridian_mms_velocity(s, x, t) +
           ξ * meridian_mms_strain_rate(s, x, t) +
           SVector(ω, -ω)
end

"The temperature-rate source [K/s] that makes the manufactured fields exact."
function meridian_mms_energy_source(s::InertMeridian, x, t)
    ρc = _meridian_heat_capacity(s, meridian_mms_ξ(s, x, t), meridian_mms_T(s, x, t))
    return ForwardDiff.derivative(τ -> meridian_mms_T(s, x, τ), t) +
           _meridian_divergence(s, x, t) / ρc
end
function meridian_mms_energy_source(s::ReactingMeridian, x, t)
    ξ, T = meridian_mms_ξ(s, x, t), meridian_mms_T(s, x, t)
    heat = s.material.reactions[1].heat(T, Tuple(ξ)) * _meridian_reaction_rate(s, ξ, T)
    ∇T = ForwardDiff.gradient(y -> meridian_mms_T(s, y, t), x)
    return ForwardDiff.derivative(τ -> meridian_mms_T(s, x, τ), t) +
           dot(meridian_mms_velocity(s, x, t), ∇T) +
           (_meridian_divergence(s, x, t) + heat) / _meridian_heat_capacity(s, ξ, T)
end

# ----------------------------------------------------------------------------
# The solutions
# ----------------------------------------------------------------------------

_meridian_inert() = Material(
    name = :meridian_inert,
    components = (
        SolidComponent(:a, ρ = 800.0, c = 1000.0, k = 1.0),
        SolidComponent(:b, ρ = 1200.0, c = 1400.0, k = 0.5),
    ),
    reactions = (),
)

# K(600 K) = 0.08 1/s, so the solid's concentration stays above 90 kg/m³, far
# from the depletion limiter's threshold of 1 kg/m³.
_meridian_reacting() = Material(
    name = :meridian_reacting,
    components = (
        SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 1.0, λ = 0.0, ρ_intrinsic = 1500.0),
        GaseousComponent(:g, M = 0.028, c = 1000.0, k = 0.03),
    ),
    reactions = (
        Reaction(
            :pyrolysis,
            1 => 2;
            A = 0.08 * exp(5e4 / (Pyrolysis.Materials.R_GAS * 600.0)),
            E = 5e4,
            h = 1e5,
        ),
    ),
)

"""
    meridian_mms(name) -> MeridianMMS

The manufactured solutions by name. Over inert solids:

- `:uniform`: uniform fields under the general motion;
- `:axial`: fields of `(r, t)`, the mesh moving along the height;
- `:radial`: fields of `(z, t)`, the mesh moving along the radius;
- `:general`: fields of `(r, z, t)` under the general motion;
- `:stretch`: the same fields under the uniform contraction.

Under a reacting solid that moves its own mesh: `:axial_columns` and
`:radial_columns`.
"""
function meridian_mms(name::Symbol)
    profile(A; a = 0, b = 0, φ = 0.0) = MeridianProfile(A, a, b, φ)
    if name === :axial_columns || name === :radial_columns
        return ReactingMeridian(
            name === :axial_columns ? 2 : 1,
            profile(15.0; a = 1, b = 1),
            profile(0.3; a = 1, b = 1),
            _meridian_reacting(),
        )
    end
    inert(motion, T, ξ...) = InertMeridian(motion, T, ξ, _meridian_inert())
    name === :uniform && return inert(:general, profile(0.0), profile(0.0), profile(0.0))
    name === :axial && return inert(
        :axial,
        profile(50.0; a = 1),
        profile(0.25; a = 1),
        profile(-0.2; a = 1),
    )
    name === :radial && return inert(
        :radial,
        profile(50.0; b = 1, φ = 0.3),
        profile(0.25; b = 1, φ = 0.4),
        profile(0.2; b = 1, φ = 0.2 - π / 2),
    )
    name in (:general, :stretch) && return inert(
        name,
        profile(50.0; a = 1, b = 1),
        profile(0.25; a = 1, b = 1, φ = 0.4),
        profile(0.2; a = 1, b = 1, φ = 0.2 - π / 2),
    )
    throw(ArgumentError("no manufactured solution of the meridian section named $name"))
end

"""
    meridian_mms_distortion(s, x) -> SVector{2}

Where the node at `x` of the section's rectangular mesh starts: a smooth
distortion that keeps the outline. Under a motion along one axis the lines
of nodes along that axis stay straight; under `:stretch` the mesh stays
rectangular.
"""
function meridian_mms_distortion(s::MeridianMMS, x)
    ρ, ζ = x[1] / MERIDIAN_MMS_R, x[2] / MERIDIAN_MMS_H
    along = s isa ReactingMeridian ? (:radial, :axial)[s.columns] : s.motion
    along === :stretch && return SVector(x[1], x[2])
    along === :axial && return SVector(
        x[1] + 8e-4 * sin(π * ρ),
        x[2] + 6e-4 * sin(π * ζ) * sin(2π * ρ + 0.6),
    )
    along === :radial &&
        return SVector(x[1] + 6e-4 * sin(π * ρ) * sin(2π * ζ), x[2] + 8e-4 * sin(π * ζ))
    return SVector(
        x[1] + 6e-4 * sin(π * ρ) * sin(2π * ζ),
        x[2] + 6e-4 * sin(π * ζ) * sin(2π * ρ + 0.6),
    )
end
