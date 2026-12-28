# Exact series barriers are discontinuous when their support appears or
# disappears. Check the channels actually used, while retaining invariant
# barriers, identically closed mixtures, and purely parallel weighted rules.
# The liquid of a phase change can condense in any cell: it is available and
# changed everywhere. Where the cells hold different components (`held`,
# components × cells), a cell holds no other: a cell that holds no gas has no
# transport to check, and moving transport imports into a cell only the
# components it holds.
function validate_transport_support(material, ξ0; moving_support = false, held = nothing)
    has_gas(material) || return nothing
    liquids = Int[pc.liquid for pc in material.phase_changes]
    holds(j, i) = held === nothing || held[j, i]
    gases = findall(is_gas, material.components)
    participating=[
        j for j in eachindex(material.components) if
        participates_in_transport(material.components[j])
    ]
    for channel in (:λ, :κ)
        channel===:λ && material.gas_transport isa DustyGas && continue
        spec=getproperty(material.mixing, channel)
        (spec.rule==SERIES || (spec.rule==WEIGHTED && spec.β<1)) || continue
        laws=AbstractPropertyFunction[]
        for j in participating
            c=material.components[j]
            law=channel===:λ ? c.gas_transfer_coeff : c.permeability
            law === nothing && throw(
                ArgumentError(
                    "active lumped transport requires an explicit condensed λ coefficient",
                ),
            )
            push!(laws, law)
        end
        isempty(laws) && continue
        zeroids=[participating[k] for k in eachindex(laws) if identically_zero(laws[k])]
        isempty(zeroids) && continue
        length(zeroids)==length(laws) && continue
        for i in axes(ξ0, 2)
            all(j -> holds(j, i), gases) || continue
            # Reachability, not merely membership in the reaction network:
            # with the depletion limiter an absent precursor cannot react.
            # Moving transport may import any initially present component.
            available=Set(
                j for j in eachindex(material.components) if holds(j, i) && (
                    (moving_support ? any(>(0), view(ξ0, j, :)) : ξ0[j, i]>0) ||
                    is_gas(material.components[j]) ||
                    j in liquids
                )
            )
            changed=Set{Int}(j for j in liquids if holds(j, i))
            again=true
            while again
                again=false
                for rxn in material.reactions
                    rxn.A==0 && continue
                    holds(rxn.reactant, i) || continue
                    (material.depletion_limiter.enabled && !(rxn.reactant in available)) &&
                        continue
                    push!(changed, rxn.reactant)
                    for (j, yield) in rxn.products
                        yield>0 || continue
                        push!(changed, j)
                        if !(j in available)
                            push!(available, j)
                            again=true
                        end
                    end
                end
            end
            persistent=any(j->ξ0[j, i]>0 && !(j in changed), zeroids) && !moving_support
            persistent && continue
            risky=filter(
                j->(j in changed) ||
                   (moving_support && holds(j, i) && any(>(0), view(ξ0, j, :))),
                zeroids,
            )
            isempty(risky) && continue
            names=map(j->material.components[j].name, risky)
            throw(
                ArgumentError(
                    "active series $channel channel can change support of zero-coefficient component(s) $names in cell $i; specify a continuous physical mixing closure or an explicit support event",
                ),
            )
        end
    end
    return nothing
end
