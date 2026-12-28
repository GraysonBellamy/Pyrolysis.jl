# ============================================================================
# Variable cross section
# ============================================================================

# Width of the band on each side of [0, 1] into which the conversion is
# clamped before the lateral law: the clamp is the identity on every physical
# conversion and bounds the law's argument on trial states.
const LATERAL_CLAMP_WIDTH = 1e-3

"""
	LateralShrinkage{F,NC}

The variable cross section of a column whose area follows the material's
lateral shrinkage law, `A = A₀ law(χ̄)`, with `χ̄ = Σ Gᵢ / Σ Mᵢ` the column's
conversion: `Gᵢ` the cumulative dry pyrolysis gas cell `i` has produced, its
source the dry-gas reaction rates, and `Mᵢ` its initial dry solid mass. Two
algebraic rows close it:

	0 = A − A₀ law(χ̄_c),
	0 = θ_A − (d/dt) log law(χ̄_c),

the second the logarithmic rate of the first along `(Σ Ġ, Σ Ṁ)`, so the area
row's own rate is exactly `θ_A A`. `χ̄_c` is `χ̄` smoothly clamped into
`[−w, 1 + w]` (`w = LATERAL_CLAMP_WIDTH`), the identity on `[0, 1]`, and `Σ M`
is smoothly floored at `M_floor`. Both rows read every cell's history pair,
the lateral one also its rates: they are the system's two dense rows. On a mesh
of two dimensions the sums run over every cell of the mesh and `A₀` is the
mesh's cross-section measure, the depth `Θ₀` of a planar section or the wedge
angle of a meridian section, so that `A/A₀` is the law's ratio on every mesh
and its square root the section's uniform lateral stretch
([`LateralStretch`](@ref)): the depth in force is then `Θ₀ √(A/A₀)`
([`LateralMeasure`](@ref Pyrolysis.Meshes.LateralMeasure)), and a meridian
section keeps its wedge angle, its radii taking the stretch.

`dry_gas` flags the dry pyrolysis gases, the gases the solids give off
through the reaction graph ([`dry_gas_flags`](@ref)).
"""
struct LateralShrinkage{F,NC}
    law::F
    A₀::Float64
    dry_gas::NTuple{NC,Bool}
    M_floor::Float64
end

"""
	LateralShrinkage(material, A₀, M₀)

The cross section of a mesh of initial cross-section measure `A₀` (a line's
area [m²], a planar section's depth [m], a meridian section's wedge angle
[rad]) whose cells together hold the initial dry solid mass `M₀` [kg]. The
material's law must be positive and finite on `[−w, 1 + w]` and equal one at
zero conversion, and the cells must hold dry solid. The dry gases are those of
[`dry_gas_flags`](@ref), which throws when a gas descends from the solids and
from another reactant as well.
"""
function LateralShrinkage(material::Material{NC}, A₀::Real, M₀::Real) where {NC}
    law = material.lateral_shrinkage_law
    law === nothing && throw(ArgumentError("the material has no lateral shrinkage law"))
    M₀ > 0 || throw(
        ArgumentError(
            "a lateral shrinkage law needs dry solid mass: the column's conversion " *
            "is the dry gas produced over the initial dry solid mass, which is zero",
        ),
    )
    w = LATERAL_CLAMP_WIDTH
    for χ in range(-w, 1 + w; length = 201)
        a = law(χ)
        (isfinite(a) && a > 0) || throw(
            ArgumentError(
                "the lateral shrinkage law must be positive and finite on " *
                "[$(-w), $(1 + w)]; law($χ) = $a",
            ),
        )
    end
    abs(law(0.0) - 1) <= 1e-12 || throw(
        ArgumentError(
            "the lateral shrinkage law must equal one at zero conversion; law(0) = " *
            "$(law(0.0))",
        ),
    )
    return LateralShrinkage(law, Float64(A₀), dry_gas_flags(material), 1e-8 * M₀)
end

@inline _clamped_conversion(χ) =
    smooth_clamp(χ, -LATERAL_CLAMP_WIDTH, 1 + LATERAL_CLAMP_WIDTH, LATERAL_CLAMP_WIDTH)

"""
	chi_bar(lateral, ΣG, ΣM)

The column conversion `Σ G / Σ M`, the denominator smoothly floored.
"""
@inline chi_bar(lat::LateralShrinkage, ΣG, ΣM) = ΣG / smooth_floor(ΣM, lat.M_floor)

@inline _log_area_ratio(lat::LateralShrinkage, ΣG, ΣM) =
    log(lat.law(_clamped_conversion(chi_bar(lat, ΣG, ΣM))))

# The logarithmic rate of the area along the history rates.
@inline _lateral_rate(lat::LateralShrinkage, ΣG, ΣM, ΣĠ, ΣṀ) =
    ForwardDiff.derivative(τ -> _log_area_ratio(lat, ΣG + τ * ΣĠ, ΣM + τ * ΣṀ), 0.0)

"""
	lateral_rows(lateral, s) -> SVector{2}

The residuals of the area row and the lateral-rate row at the column sums
`s = (Σ G, Σ M, Σ Ġ, Σ Ṁ, θ_A, A)`. Every dependence of the two rows on the
state passes through these six numbers, which is how their Jacobian rows are
assembled.
"""
@inline function lateral_rows(lat::LateralShrinkage, s::SVector{6})
    ΣG, ΣM, ΣĠ, ΣṀ, θ_A, A = s
    χ = _clamped_conversion(chi_bar(lat, ΣG, ΣM))
    return SVector(A - lat.A₀ * lat.law(χ), θ_A - _lateral_rate(lat, ΣG, ΣM, ΣĠ, ΣṀ))
end

"""
	consistent_lateral(lateral, ΣG, ΣM, ΣĠ, ΣṀ) -> (A, θ_A)

The area and lateral rate that satisfy both rows.
"""
function consistent_lateral(lat::LateralShrinkage, ΣG, ΣM, ΣĠ, ΣṀ)
    χ = _clamped_conversion(chi_bar(lat, ΣG, ΣM))
    return lat.A₀ * lat.law(χ), _lateral_rate(lat, ΣG, ΣM, ΣĠ, ΣṀ)
end

# History sources: the dry gas each cell's reactions produce, and none for
# the initial dry solid mass.
@inline _history_sources!(c, ::Nothing, topo) = nothing

function _history_sources!(
    c::Contributions{NC},
    lat::LateralShrinkage{F,NC},
    topo::MeshTopology,
) where {F,NC}
    @inbounds for i = 1:n_cells(topo)
        S = zero(eltype(c.S_carried))
        for j = 1:NC
            lat.dry_gas[j] && (S += c.S_mass[j, i])
        end
        c.S_carried[1, i] = S
        c.S_carried[2, i] = zero(S)
    end
    return nothing
end

"""
	LateralStretch{L}

The lateral shrinkage law of a mesh of two dimensions under the column closure: the
material's [`LateralShrinkage`](@ref) `law`, the coordinate axis `axis` the columns
do not run along, the plane `origin` of that axis the section shrinks towards, and
the share `unresolved` of the lateral rate `θ_A` the section does not resolve,
`(3 − g)/2` with `g` the mesh's geometric dimension: one half on a planar section,
whose depth takes it, and none on a meridian section, whose radii and hoop take it
all. Every node's velocity along `axis` is the uniform stretch `(x − origin) θ_A/2`,
whose sweep is `(g − 1) θ_A V/2` in a cell of volume `V`, so that with `θ_⊥ =
unresolved θ_A` each balance holds the whole of `θ_A V`, as a line's.
"""
struct LateralStretch{L<:LateralShrinkage}
    law::L
    axis::Int
    origin::Float64
    unresolved::Float64
end

# The law's two rows, its consistent area and rate and its history sources are a
# line's.
@inline lateral_rows(lat::LateralStretch, s::SVector{6}) = lateral_rows(lat.law, s)
consistent_lateral(lat::LateralStretch, ΣG, ΣM, ΣĠ, ΣṀ) =
    consistent_lateral(lat.law, ΣG, ΣM, ΣĠ, ΣṀ)
@inline _history_sources!(c::Contributions, lat::LateralStretch, topo::MeshTopology) =
    _history_sources!(c, lat.law, topo)

const LateralClosure{X} = PotentialClosure{BitVector,X,<:LateralStretch}

# The node velocities under a lateral law: along the columns the potential's, along
# the lateral axis the law's at every node.
function _potential_velocities!(
    w,
    cl::LateralClosure,
    ds::DerivedState{NC,T,<:MeshGeometry{D}},
) where {NC,T,D}
    g = ds.geometry
    (; axis, origin) = cl.lateral
    rate = ds.θ_A[] / 2
    @inbounds for nd in eachindex(cl.corners)
        W = _node_weight(cl, g, ds.active, nd)
        G = _node_gradient(cl, g, ds.active, ds.multiplier, nd)
        for k = 1:D
            j = D * (nd - 1) + k
            w[j] =
                k == axis ? (ds.x[j] - origin) * rate :
                cl.free[j] && W > 0 ? G[k] / W : zero(eltype(w))
        end
    end
    return w
end

function closure_rows!(
    c::Contributions{NC},
    cl::LateralClosure,
    ds::DerivedState{NC},
    topo::MeshTopology,
    material::Material{NC},
    t,
) where {NC}
    @inbounds for i = 1:n_cells(topo)
        V = ds.V_eval[i]
        dξ = ntuple(j -> c.S_mass[j, i] / V, Val(NC))
        c.θ[i] = volume_change_rate(dξ, material)
    end
    _history_sources!(c, cl.lateral, topo)
    multiplier_rows!(c, cl, ds, topo)
    return nothing
end

# The balances under a lateral law, less the share of the lateral rate the section
# does not resolve.
function multiplier_rows!(
    c::Contributions,
    cl::LateralClosure,
    ds::DerivedState,
    topo::MeshTopology,
)
    g = ds.geometry
    θ_out = cl.lateral.unresolved * ds.θ_A[]
    @inbounds for i = 1:n_cells(topo)
        c.r_multiplier[i] = _sweep_rate(g, topo, i, ds.w) - (c.θ[i] - θ_out) * ds.V_eval[i]
    end
    return nothing
end

# The volume rates the multipliers' velocities sweep under a lateral law: the cells'
# rates less the unresolved share and less the sweep of the law's velocities.
function _balance_rates(cl::LateralClosure, c, ds, topo::MeshTopology{D}, live) where {D}
    (; axis, origin, unresolved) = cl.lateral
    rate = ds.θ_A[] / 2
    u = zeros(D * n_nodes(topo))
    for nd = 1:n_nodes(topo)
        j = D * (nd - 1) + axis
        u[j] = (ds.x[j] - origin) * rate
    end
    θ_out = unresolved * ds.θ_A[]
    g = ds.geometry
    return [(c.θ[i] - θ_out) * ds.V_eval[i] - _sweep_rate(g, topo, i, u) for i in live]
end

# The coordinates no velocity moves: the held components, but for the lateral ones,
# which the law moves at every node.
function held_positions(cl::LateralClosure)
    held = .!cl.free
    D = length(cl.free) ÷ length(cl.corners)
    for nd in eachindex(cl.corners)
        held[D*(nd-1)+cl.lateral.axis] = false
    end
    return held
end
