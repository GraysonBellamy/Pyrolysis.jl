# ============================================================================
# Reactions
# ============================================================================

"""
	ReactionKernel{C} <: Kernel

Arrhenius kinetics evaluated at the trial temperature: per cell the reaction
mass sources `ωᵢⱼ Vᵢ` and the reaction heat `Q_rxn(Tᵢ) Vᵢ`, with the heats quoted
at the local temperature.

The rates carry the material's [`DepletionLimiter`](@ref), so an absent or negative trial
concentration is never consumed whatever the reaction order, and every rate is
finite with a finite derivative at any real state; a cell in which every
reaction lacks a reactant contributes nothing and is not evaluated.

A reaction with a [`VapourPressureLimit`](@ref) has its rate multiplied by the
limit's factor at the cell's trial temperature, pore fraction `φ` and vapour
concentration ([`apply_vapour_limits!`](@ref Pyrolysis.Physics.apply_vapour_limits!));
the rates of reactions without one are not touched.

A reaction of order other than one is evaluated on the conversion of its reactant
against its reference: `reference` holds each reaction's lineage inventory in each
cell [kg] (reactions × cells). A cell keeps its material, so the reference stays
what it started as; it is zero for a first-order reaction, which does not read
it, and for any other where the cell holds none of the lineage, which leaves its
rate and heat zero there. `C` is whether any reaction has such an order; if none
does, no cell reads its references.
"""
struct ReactionKernel{C} <: Kernel
    limiter::DepletionLimiter
    reference::Matrix{Float64}
end

"""
	ReactionKernel(material, reference)

The reaction kernel with the material's depletion limiter and the references
of its reactions.
"""
ReactionKernel(material::Material, reference::Matrix{Float64}) =
    ReactionKernel{needs_lineage(material)}(material.depletion_limiter, reference)

# The reference concentrations of the reactions in cell `i` of volume `V`.
@inline _references(::ReactionKernel{false}, i, V, ::Val{NR}) where {NR} =
    ntuple(_ -> NaN, Val(NR))
@inline _references(kernel::ReactionKernel{true}, i, V, ::Val{NR}) where {NR} =
    ntuple(r -> kernel.reference[r, i] / V, Val(NR))

# Whether every reaction has a reactant at or below zero in `ξ`: under an
# enabled one-sided limiter its rate and every derivative of it are then
# exactly zero.
@inline _all_quenched(ξ, reactions::Tuple) =
    _quenched(first(reactions), ξ) && _all_quenched(ξ, Base.tail(reactions))
@inline _all_quenched(ξ, ::Tuple{}) = true
@inline _quenched(rxn, ξ) = ξ[rxn.reactant] <= 0

function contribute!(
    c::Contributions{NC},
    kernel::ReactionKernel,
    ds::DerivedState{NC},
    topo::MeshTopology,
    material::Material{NC,NR},
    t,
) where {NC,NR}
    @inbounds for i = 1:n_cells(topo)
        ξ = ntuple(j -> ds.ξ[j, i], Val(NC))
        kernel.limiter.enabled && _all_quenched(ξ, material.reactions) && continue
        T = ds.T_trial[i]
        V = ds.V_eval[i]
        ξ_ref = _references(kernel, i, V, Val(NR))
        evaluate_reactions!(c.rates, c.heats, ξ, T, material, kernel.limiter, ξ_ref)
        apply_vapour_limits!(c.rates, material.reactions, ξ, T, ds.φ[i])
        species_source_terms!(c.species, c.rates, material)
        for j = 1:NC
            c.S_mass[j, i] += c.species[j] * V
        end
        c.S_energy[i] += reaction_heat_source(c.rates, c.heats) * V
    end
    return c
end
