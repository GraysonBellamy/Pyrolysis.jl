# ============================================================================
# Conduction with the material's frame at the faces
# ============================================================================

"""
	FaceFrames{D,L,Mats}

The orientation of a material whose conductivity differs between its axes, as
the conduction and thermal boundary kernels read it on a fixed mesh of `D > 1`
dimensions: `frame[f]` holds, column by column, the parts `p_a` of the three
material axes that lie in the mesh's `D` directions at the centre of face `f`
(the first `D` rows of the frame there); `axes` holds the material along each
of its three axes ([`along_axis`](@ref)).

The conductivity tensor of cell `i` at face `f` is the in-plane block
`K = Σ_a k_a p_a p_aᵀ` of `Q diag(k) Qᵀ`, `k_a` the cell's conductivity along
axis `a`, mixed from its components' by the material's own rule at the cell's
mixing fractions and trial temperature. It is symmetric by construction, and
both cells of a face form it with the frame of that face.
"""
struct FaceFrames{D,L,Mats<:Tuple}
    frame::Vector{SMatrix{D,3,Float64,L}}
    axes::Mats
end

"""
	with_frames(kernel::ConductionKernel, frames) -> ConductionKernel

`kernel` forming each face's conductivity tensor from the [`FaceFrames`](@ref)
`frames`; `kernel` itself where `frames` is `nothing`. The kernel is the
conduction kernel of a fixed mesh of more than one dimension that holds no
conductivity table, contact table or mirror table yet (attach a mirror table
after the frames, [`with_mirror`](@ref)); any other is refused.
"""
with_frames(kernel::ConductionKernel, ::Nothing) = kernel
with_frames(k::ConductionKernel{Nothing,true,Nothing,Nothing}, frames::FaceFrames) =
    ConductionKernel{typeof(frames),true,Nothing}(k.d_floor, frames, nothing)
with_frames(::ConductionKernel, ::FaceFrames) = throw(
    ArgumentError(
        "the material's frames are attached to the conduction kernel of a fixed mesh " *
        "of more than one dimension that holds no conductivity table, contact table " *
        "or mirror table yet",
    ),
)

"""
	axis_rows(kernels::Tuple) -> Int

The rows the contributions buffer keeps per cell for the conductivities along
the material axes: 3 where the conduction kernel holds [`FaceFrames`](@ref),
0 otherwise.
"""
axis_rows(kernels::Tuple) = _axis_rows(find_kernel(ConductionKernel, kernels))
_axis_rows(::Any) = 0
_axis_rows(::ConductionKernel{<:FaceFrames}) = 3

"""
	axis_conductivities(frames::FaceFrames, ds, i) -> SVector{3}
	axis_conductivities(frames::FaceFrames, ξ::Tuple, T) -> SVector{3}
	axis_conductivities(c::Contributions, i) -> SVector{3}

The unfloored conductivities [W/(m·K)] of a cell along the three material
axes, each mixed by its axis's material ([`FaceFrames`](@ref)'s `axes`) at the
mixing fractions of the material along the first axis: of cell `i` of the
derived state `ds` at its trial temperature, the values the derived state's
scalar conductivity is formed from; of a cell of concentrations `ξ` at the
temperature `T`; or as the conduction kernel stored them in the contributions
`c`.
"""
@inline function axis_conductivities(frames::FaceFrames, ds::DerivedState{NC}, i) where {NC}
    @inbounds begin
        Tt = ds.T_trial[i]
        ξ⁺ = ntuple(j -> ds.ξ⁺[j, i], Val(NC))
    end
    return axis_conductivities(frames, ξ⁺, Tt)
end
@inline function axis_conductivities(frames::FaceFrames, ξ::Tuple, T)
    axes = frames.axes
    v = mixing_volume_fractions(ξ, T, axes[1])
    return SVector(
        conductivity_of_fractions(v, T, axes[1]),
        conductivity_of_fractions(v, T, axes[2]),
        conductivity_of_fractions(v, T, axes[3]),
    )
end
@inline axis_conductivities(c::Contributions, i) =
    SVector(c.axis_conductivity[1, i], c.axis_conductivity[2, i], c.axis_conductivity[3, i])

# Where a fit reads a cell's conductivities along the axes: the contributions
# buffer the residual filled, or (`nothing`) the derived state.
@inline _conductivities(c::Contributions, frames, ds, i) = axis_conductivities(c, i)
@inline _conductivities(::Nothing, frames, ds, i) = axis_conductivities(frames, ds, i)

# K n for the frame `P` of a face and the conductivities `k` along the axes:
# P (k ⊙ (Pᵀ n)).
@inline _oriented_direction(P::SMatrix, k::SVector{3}, n::SVector) = P * (k .* (P' * n))

# The conductivities along the axes into the buffer, the gradient fits, then
# the transmission flux of every interior live face, both cells' tensors in the
# frame of the face.
function contribute!(
    c::Contributions,
    kernel::ConductionKernel{<:FaceFrames},
    ds::DerivedState,
    topo::MeshTopology{D},
    material,
    t,
) where {D}
    g = ds.geometry
    frames = kernel.tensor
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
    _oriented_gradients!(c, kernel, ds, topo)
    @inbounds for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        (nb == 0 || !(ds.active[o] && ds.active[nb])) && continue
        floor = kernel.d_floor[f]
        d_o = smooth_floor(_metric(kernel, center_to_face_distance(g, topo, f, o)), floor)
        d_n = smooth_floor(_metric(kernel, center_to_face_distance(g, topo, f, nb)), floor)
        c.F_energy[f] += _oriented_face_flux(kernel, c, ds, g, Val(D), f, o, nb, d_o, d_n)
    end
    return c
end

# The transmission flux with both cells' tensors formed in the frame of face
# `f`: its normal part and its tangential part.
@inline function _oriented_face_flux(
    kernel,
    c,
    ds,
    g,
    ::Val{D},
    f,
    o,
    nb,
    d_o,
    d_n,
) where {D}
    P = @inbounds kernel.tensor.frame[f]
    n = _metric(kernel, g.face_normal[f])
    Kn_o = _oriented_direction(P, axis_conductivities(c, o), n)
    Kn_n = _oriented_direction(P, axis_conductivities(c, nb), n)
    a_o, a_n = dot(n, Kn_o), dot(n, Kn_n)
    δ = d_o + d_n
    a_f = guarded_harmonic_mean(a_o, a_n, d_o, d_n)
    q = -a_f * (ds.T[nb] - ds.T[o]) / δ
    b_o, b_n = Kn_o - a_o * n, Kn_n - a_n * n
    b_f =
        (d_o * a_n * b_o + d_n * a_o * b_n) / (d_o * a_n + d_n * a_o + FACE_MEAN_GUARD * δ)
    d = _metric(kernel, g.cell_center[nb]) - _metric(kernel, g.cell_center[o])
    r = d - dot(n, d) * n
    ∇T = (d_n * cell_gradient(c, Val(D), o) + d_o * cell_gradient(c, Val(D), nb)) / δ
    return q - dot(b_f - a_f * r / δ, ∇T)
end

# The least-squares gradient of every live cell, each face neighbour at its
# transmission image in the frame of the shared face, the conductivities along
# the axes read from the buffer.
function _oriented_gradients!(c, kernel, ds, topo::MeshTopology{D}) where {D}
    T = eltype(c.gradient)
    @inbounds for i = 1:n_cells(topo)
        M = zero(SMatrix{D,D,T})
        b = zero(SVector{D,T})
        if ds.active[i]
            M, b = _oriented_normal_equations(kernel, ds, topo, i, T, c)
            M += _regularization(M)
        end
        ∇T = abs(primal(det(M))) > 0 ? M \ b : zero(SVector{D,T})
        for k = 1:D
            c.gradient[k, i] = ∇T[k]
        end
    end
    return nothing
end

# Whether boundary face `f` takes the mirror datum.
@inline _mirrored(::Nothing, f) = false
@inline _mirrored(mirror::Vector{Bool}, f) = @inbounds mirror[f]

# The normal matrix and right-hand side of live cell `i`'s fit, element type
# `T`: each live face neighbour at its transmission image in the frame of the
# shared face, a face that takes the mirror datum its `n nᵀ`; the cells'
# conductivities along the axes from `source` (the buffer, or `nothing` for
# the derived state).
@inline function _oriented_normal_equations(
    kernel,
    ds,
    topo::MeshTopology{D},
    i,
    ::Type{T},
    source,
) where {D,T}
    M = zero(SMatrix{D,D,T})
    b = zero(SVector{D,T})
    frames = kernel.tensor
    k_i = _conductivities(source, frames, ds, i)
    for f in topo.cells[i].faces
        o, nb = topo.faces[f].cells
        j = o == i ? nb : o
        if j == 0
            _mirrored(kernel.mirror, f) || continue
            n = _metric(kernel, ds.geometry.face_normal[f])
            M += n * n'
            continue
        end
        ds.active[j] || continue
        Mj, bj = _oriented_datum(
            kernel,
            ds,
            f,
            i,
            j,
            k_i,
            _conductivities(source, frames, ds, j),
        )
        M += Mj
        b += bj
    end
    return M, b
end

# The term of face neighbour `j` across face `f` in cell `i`'s fit, the two
# cells' conductivities along the axes `k_i`, `k_j`: its transmission image,
# or the insulated-face row where it does not conduct normal to the face (none
# if neither cell does), the branch chosen on the plain values.
@inline function _oriented_datum(kernel, ds, f, i, j, k_i, k_j)
    g = ds.geometry
    P = @inbounds kernel.tensor.frame[f]
    n = _metric(kernel, g.face_normal[f])
    Kn_i, Kn_j = _oriented_direction(P, k_i, n), _oriented_direction(P, k_j, n)
    a_j = dot(n, Kn_j)
    if primal(a_j) <= INSULATING_NEIGHBOUR * primal(dot(n, Kn_i))
        ee = dot(Kn_i, Kn_i)
        return (primal(ee) > 0 ? (Kn_i * Kn_i') / ee : zero(Kn_i * Kn_i')), zero(Kn_i)
    end
    x_i, x_j = _metric(kernel, g.cell_center[i]), _metric(kernel, g.cell_center[j])
    s = dot(n, x_j - _metric(kernel, g.face_center[f]))
    d = x_j - x_i + s * (Kn_i - Kn_j) / a_j
    w = 1 / dot(d, d)
    return w * (d * d'), w * (ds.T[j] - ds.T[i]) * d
end

# The fit as `gradient_support` reads it, the conductivities from the derived
# state.
@inline _normal_equations(
    kernel::ConductionKernel{<:FaceFrames,F,C,Nothing},
    ds,
    topo::MeshTopology{D},
    i,
    ::Type{T},
) where {F,C,D,T} = _oriented_normal_equations(kernel, ds, topo, i, T, nothing)
@inline _normal_equations(
    kernel::ConductionKernel{<:FaceFrames,F,C,Vector{Bool}},
    ds,
    topo::MeshTopology{D},
    i,
    ::Type{T},
) where {F,C,D,T} = _oriented_normal_equations(kernel, ds, topo, i, T, nothing)

# The normal conductivity `n·K·n` of boundary face `f`'s cell `i` and the cross
# part `t·∇T_i` of the flux conducted from the face into the cell, the cell's
# tensor formed in the frame of the face.
@inline function _boundary_conduction(
    A::FaceFrames,
    c,
    ds,
    topo::MeshTopology{D},
    f,
    i,
    d,
) where {D}
    g = ds.geometry
    n = _outward(topo, f, i) * g.face_normal[f]
    Kn = _oriented_direction((@inbounds A.frame[f]), axis_conductivities(c, i), n)
    k_n = dot(n, Kn)
    t = Kn - k_n * (g.face_center[f] - g.cell_center[i]) / d
    return k_n, dot(t, cell_gradient(c, Val(D), i))
end
