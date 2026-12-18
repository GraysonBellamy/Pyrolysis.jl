# ============================================================================
# Conduction on a fixed mesh whose faces are K-orthogonal
# ============================================================================

"""
	TwoPoint(frames)

The conduction of a fixed mesh of more than one dimension on which, at every
face that carries heat and for every state, `K n` lies along the line the flux
is taken along (the two cell centres of an interior face; the cell centre and
the face centre of a boundary face): the part of the transmission flux
tangential to the face vanishes there, so the flux is its two-point part,
`q_f = −a_f (T_nb − T_o)/δ` with `a_i = n·K_i n` and `a_f` their guarded
harmonic mean, no cell fits a temperature gradient, and a cell's rows reach
its face neighbours alone. A boundary face conducts
`(n·K·n)(T_s − T_cell)/d`, with no cross part. `frames` is what the kernel
would hold otherwise: `nothing` where each cell has one conductivity, the
material's frames at the faces ([`FaceFrames`](@ref), holding no faces under a
prescribed temperature) where it differs between the axes.
"""
struct TwoPoint{A}
    frames::A
end

"""
	with_two_point(kernel::ConductionKernel) -> ConductionKernel

The conduction kernel of a fixed mesh of more than one dimension, with or
without the material's frames and holding no contact or mirror table, in its
two-point form ([`TwoPoint`](@ref)).
"""
with_two_point(k::ConductionKernel{A,true,Nothing,Nothing}) where {A} =
    ConductionKernel{TwoPoint{A},true,Nothing}(k.d_floor, TwoPoint(k.frames), nothing)

_axis_rows(::ConductionKernel{<:TwoPoint{<:FaceFrames}}) = 3

# The conductivities along the material axes into the buffer, which the
# thermal boundary reads: none without frames.
@inline _axis_conductivities!(c, ::Nothing, ds, topo) = nothing
function _axis_conductivities!(c::Contributions, frames::FaceFrames, ds, topo)
    size(c.axis_conductivity) == (3, n_cells(topo)) || throw(
        DimensionMismatch(
            "the contributions buffer holds no rows for the conductivities along the " *
            "material axes: Contributions{T}(...; axis_rows = 3)",
        ),
    )
    @inbounds for i = 1:n_cells(topo)
        k = axis_conductivities(frames, ds, i)
        for a = 1:3
            c.axis_conductivity[a, i] = k[a]
        end
    end
    return nothing
end

# `n·K_i n` of cell `i` at face `f`.
@inline _conductivity_along(::Nothing, c, ds, f, i, n) =
    dot(n, _flux_direction(nothing, ds, i, n))
@inline _conductivity_along(A::FaceFrames, c, ds, f, i, n) =
    dot(n, _oriented_direction((@inbounds A.frame[f]), axis_conductivities(c, i), n))

# The conductivities along the axes into the buffer where the kernel holds
# frames, then the two-point flux of every interior live face.
function contribute!(
    c::Contributions,
    kernel::ConductionKernel{<:TwoPoint},
    ds::DerivedState,
    topo::MeshTopology{D},
    material,
    t,
) where {D}
    g = ds.geometry
    A = kernel.frames.frames
    _axis_conductivities!(c, A, ds, topo)
    @inbounds for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        (nb == 0 || !(ds.active[o] && ds.active[nb])) && continue
        floor = kernel.d_floor[f]
        d_o = smooth_floor(_metric(kernel, center_to_face_distance(g, topo, f, o)), floor)
        d_n = smooth_floor(_metric(kernel, center_to_face_distance(g, topo, f, nb)), floor)
        n = _metric(kernel, g.face_normal[f])
        a_o = _conductivity_along(A, c, ds, f, o, n)
        a_n = _conductivity_along(A, c, ds, f, nb, n)
        a_f = guarded_harmonic_mean(a_o, a_n, d_o, d_n)
        c.F_energy[f] += -a_f * (ds.T[nb] - ds.T[o]) / (d_o + d_n)
    end
    return c
end

# No cell of a two-point kernel fits a gradient; the second method keeps the
# pair with the line's method unambiguous.
gradient_support(::ConductionKernel{<:TwoPoint}, ds, ::MeshTopology) =
    (cells = 0, worst = NaN)
gradient_support(::ConductionKernel{<:TwoPoint}, ds, ::MeshTopology{1}) =
    (cells = 0, worst = NaN)

# The normal conductivity `n·K·n` of boundary face `f`'s cell `i`, its tensor
# formed in the frame of the face where the kernel holds frames; no cross part.
@inline function _boundary_conduction(
    A::TwoPoint,
    c,
    ds,
    topo::MeshTopology{D},
    f,
    i,
    d,
) where {D}
    n = _outward(topo, f, i) * ds.geometry.face_normal[f]
    return _conductivity_along(A.frames, c, ds, f, i, n), zero(eltype(ds.T))
end
