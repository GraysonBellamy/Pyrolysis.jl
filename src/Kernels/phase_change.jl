# ============================================================================
# Phase changes
# ============================================================================

"""
	PhaseChangeKernel <: Kernel

The two-way phase changes of a material's liquids into their vapours
([`PhaseChange`](@ref)): per live cell `i` and phase change, the rate

	ω_v = K (ξ_v^eq − ξ_v),   ξ_v^eq = φ M a(X, T) p_sat(T)/(R T),

with the moisture content `X = ξ_w/(Σₛ wₛ ξ⁺ₛ + 10⁻³ kg/m³)`, the signed
concentrations `ξ_w`, `ξ_v` of the liquid and the vapour, the positive-part
concentrations `ξ⁺ₛ` of the sorbing solids, the trial temperature `T` and the
guarded pore fraction `φ` of the derived state; it adds `−ω_v Vᵢ` to the
liquid's mass source, `+ω_v Vᵢ` to the vapour's and `−h_pc ω_v Vᵢ` to the
energy source, with the heat `h_pc = L_ref + h_v − h_w + Q_s(X, T)` built
from the cell's own sensible enthalpies `h_v`, `h_w`, so that the formation
term of the inventory form cancels them
([`phase_change_rate`](@ref), [`phase_change_heat`](@ref)).

The signed liquid and vapour make both ends restoring: a negative trial liquid
mass gives a negative activity and draws vapour back, a negative trial vapour
mass raises the rate. Dead cells contribute nothing, nor does a phase change
in a cell that does not hold its liquid ([`ComponentMask`](@ref)), whatever
its activity at zero moisture: `eligible` says in which cells each phase
change may run (phase changes × cells), `nothing` when every cell holds every
component. `setup` places the kernel after the reaction kernel, for a
material with phase changes only.
"""
struct PhaseChangeKernel{E<:Union{Nothing,Matrix{Bool}}} <: Kernel
    eligible::E
end

"""
	PhaseChangeKernel(material, mask = nothing)

The phase-change kernel of `material`, with the cells in which each phase
change may run under the [`ComponentMask`](@ref) `mask`.
"""
PhaseChangeKernel(material::Material, mask::ComponentMask) = PhaseChangeKernel([
    holds(mask, pc.liquid, i) for pc in material.phase_changes, i in axes(mask.held, 2)
],)
PhaseChangeKernel(material::Material, ::Nothing = nothing) = PhaseChangeKernel(nothing)

# Whether phase change `k` may run in cell `i`.
@inline _eligible(::Nothing, k, i) = true
@inline _eligible(eligible::Matrix{Bool}, k, i) = @inbounds eligible[k, i]

function contribute!(
    c::Contributions{NC},
    kernel::PhaseChangeKernel,
    ds::DerivedState{NC},
    topo::MeshTopology,
    material::Material{NC},
    t,
) where {NC}
    @inbounds for i = 1:n_cells(topo)
        ds.active[i] || continue
        ξ = ntuple(j -> ds.ξ[j, i], Val(NC))
        ξ⁺ = ntuple(j -> ds.ξ⁺[j, i], Val(NC))
        _phase_changes!(c, material.phase_changes, kernel.eligible, 1, ds, i, ξ, ξ⁺)
    end
    return c
end

@inline _phase_changes!(c, ::Tuple{}, eligible, k, ds, i, ξ, ξ⁺) = nothing
@inline function _phase_changes!(c, changes::Tuple, eligible, k, ds, i, ξ, ξ⁺)
    _eligible(eligible, k, i) && _phase_change!(c, first(changes), ds, i, ξ, ξ⁺)
    _phase_changes!(c, Base.tail(changes), eligible, k + 1, ds, i, ξ, ξ⁺)
    return nothing
end

@inline function _phase_change!(c, pc, ds, i, ξ, ξ⁺)
    w, v = pc.liquid, pc.vapour
    X = moisture_content(pc, ξ, ξ⁺)
    ω = _cell_rate(pc, X, ds, i, ξ)
    @inbounds begin
        h = phase_change_heat(pc, X, ds.T_trial[i], ds.h[v, i], ds.h[w, i])
        c.S_mass[w, i] -= ω
        c.S_mass[v, i] += ω
        c.S_energy[i] -= h * ω
    end
    return nothing
end

# The rate [kg/s] at which the liquid of `pc` becomes vapour in cell `i` at
# moisture content `X`, from the cell's signed concentrations `ξ`.
@inline _cell_rate(pc, X, ds, i, ξ) =
    @inbounds phase_change_rate(pc, X, ds.T_trial[i], ds.φ[i], ξ[pc.vapour]) * ds.V_eval[i]

"""
	phase_change_exchange(material, ds, i, eligible = nothing) -> (evaporation, condensation)

The gross exchange [kg/s] of the phase changes of cell `i` that
[`PhaseChangeKernel`](@ref) adds from the derived state `ds`: over the
material's phase changes, the sums of `max(ω_v Vᵢ, 0)`, the liquid that
becomes vapour, and of `max(−ω_v Vᵢ, 0)`, the vapour that condenses, each
rate read as the kernel reads it, with the kernel's `eligible` table. Both are
zero in a dead cell and for a material without phase changes.
"""
function phase_change_exchange(
    material::Material{NC},
    ds::DerivedState{NC},
    i,
    eligible = nothing,
) where {NC}
    z = zero(eltype(ds.ξ))
    ds.active[i] || return (z, z)
    ξ = ntuple(j -> ds.ξ[j, i], Val(NC))
    ξ⁺ = ntuple(j -> ds.ξ⁺[j, i], Val(NC))
    return _exchange(material.phase_changes, eligible, 1, ds, i, ξ, ξ⁺, z, z)
end

@inline _exchange(::Tuple{}, eligible, k, ds, i, ξ, ξ⁺, e, c) = (e, c)
@inline function _exchange(changes::Tuple, eligible, k, ds, i, ξ, ξ⁺, e, c)
    _eligible(eligible, k, i) ||
        return _exchange(Base.tail(changes), eligible, k + 1, ds, i, ξ, ξ⁺, e, c)
    pc = first(changes)
    ω = _cell_rate(pc, moisture_content(pc, ξ, ξ⁺), ds, i, ξ)
    return _exchange(
        Base.tail(changes),
        eligible,
        k + 1,
        ds,
        i,
        ξ,
        ξ⁺,
        e + max(ω, zero(ω)),
        c + max(-ω, zero(ω)),
    )
end
