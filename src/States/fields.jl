# ============================================================================
# Solid-carried fields
# ============================================================================

"""
	CarriedField{S}

A field carried by the solid. `frame` is `:reference` for a constant per-cell
quantity (an orientation) or `:material` for one convected with the solid;
`packed = true` stores an intensive field `a` as the inventory `Q = mₛ a` so
the solid mass flux transports it and mass-weighted means are conserved;
`source` names the per-cell source of the packed inventory: the carrier's
reaction source `a (dmₛ/dt)_rxn`, and for the deformation gradient also
`mₛ (∇vₛ) F`.
"""
struct CarriedField{S}
    name::Symbol
    frame::Symbol
    packed::Bool
    source::S
    function CarriedField(name::Symbol, frame::Symbol, packed::Bool, source::S) where {S}
        frame in (:reference, :material) ||
            throw(ArgumentError("frame must be :reference or :material, got :$frame"))
        return new{S}(name, frame, packed, source)
    end
end

"""
	CONVERSION_HISTORY

The conversion-history pair of the variable cross section: `G`, the cumulative
dry pyrolysis gas a cell has produced, sourced by the dry-gas reaction rates,
and `M`, the cell's initial dry solid mass, without a source. Both are
extensive and carried by the solid; `χᵢ = Gᵢ / Mᵢ` and the column mean is
`χ̄ = Σ G / Σ M`.
"""
const CONVERSION_HISTORY = (
    CarriedField(:G, :material, false, :dry_gas_production),
    CarriedField(:M, :material, false, :none),
)

"""
	material_axes(F, reference) -> axes

The physical directions of a material's principal axes after the deformation
`F`, for a reference frame whose columns are the axes in priority order
(wood: grain, radial, tangential). The first axis convects exactly as
`F a₁`; the second is `F a₂` less its part along the first; the third
completes a right-handed frame. An orthogonal frame cannot keep two convected
directions, so the priority decides which one is kept. In two dimensions the
two axes come back, the frame of the plane taken with the direction out of it
unstretched.

On static 3 × 3 matrices the frame is formed without allocation; this is the
rule the kernels convect the material's frames at the faces of a moving mesh
with. An axis that `F` takes to a squared length below `2 AXIS_FLOOR` is
divided by the square root of the smooth floor of that squared length
([`AXIS_FLOOR`](@ref)) and not by its own length, so that the frame stays
finite, and its derivatives too, where a trial state collapses the mesh.
"""
function material_axes(F::AbstractMatrix, reference::AbstractMatrix)
    d = size(F, 1)
    size(F) == (d, d) == size(reference) ||
        throw(DimensionMismatch("F and the reference frame must be square and alike"))
    if d == 1
        return reshape([one(eltype(F))], 1, 1)
    elseif d == 2
        o = zero(eltype(F))
        embedded = SMatrix{3,3}(F[1, 1], F[2, 1], o, F[1, 2], F[2, 2], o, o, o, one(o))
        r = zero(eltype(reference))
        frame = SMatrix{3,3}(
            reference[1, 1],
            reference[2, 1],
            r,
            reference[1, 2],
            reference[2, 2],
            r,
            r,
            r,
            one(r),
        )
        return Matrix(material_axes(embedded, frame)[SOneTo(2), SOneTo(2)])
    elseif d == 3
        return Matrix(material_axes(SMatrix{3,3}(F), SMatrix{3,3}(reference)))
    end
    throw(ArgumentError("material frames are defined in one to three dimensions"))
end
function material_axes(F::SMatrix{3,3}, reference::SMatrix{3,3})
    a1 = _unit_axis(F * reference[:, 1])
    a2 = F * reference[:, 2]
    a2 = _unit_axis(a2 - dot(a2, a1) * a1)
    return hcat(a1, a2, cross(a1, a2))
end

"""
	AXIS_FLOOR

The floor (`1e-16`) of a convected axis's squared length: `material_axes`
divides an axis by the square root of the smooth floor of its squared length
at this value, which is the axis's own length from twice the floor on.
"""
const AXIS_FLOOR = 1e-16

@inline _unit_axis(a) = a / sqrt(smooth_floor(dot(a, a), AXIS_FLOOR))

"""
	physical_tensor(principal, axes) -> SMatrix

The physical tensor `Σᵢ kᵢ êᵢ êᵢᵀ` of a material with principal values
`principal` along the columns of `axes`.
"""
function physical_tensor(principal::AbstractVector, axes::AbstractMatrix)
    d = length(principal)
    size(axes) == (d, d) || throw(DimensionMismatch("one principal value per axis"))
    return SMatrix{d,d}(axes * Diagonal(principal) * axes')
end
