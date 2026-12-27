# ============================================================================
# Conduction with the material's frame at the faces
# ============================================================================

"""
	FaceFrames{D,L,Mats,H}
	FaceFrames(frame, axes[, held])

The orientation of a material whose conductivity or gas transport laws differ
between its axes, as the conduction, gas transport and thermal boundary
kernels read it on a fixed mesh of `D > 1` dimensions: `frame[f]` holds, column by column, the parts `p_a` of the three
material axes that lie in the mesh's `D` directions at the centre of face `f`
(the first `D` rows of the frame there); `axes` holds the material along each
of its three axes ([`along_axis`](@ref)); `held` the boundary faces under a
prescribed temperature ([`HeldFaces`](@ref)), or `nothing` (the default).

The conductivity tensor of cell `i` at face `f` is the in-plane block
`K = Σ_a k_a p_a p_aᵀ` of `Q diag(k) Qᵀ`, `k_a` the cell's conductivity along
axis `a`, mixed from its components' by the material's own rule at the cell's
mixing fractions and trial temperature. It is symmetric by construction, and
both cells of a face form it with the frame of that face.

The gradient of a live cell with a face in `held` is fitted to second order,
the prescribed temperatures on those faces among its data, and the flux
conducted through such a face reads, in its part tangential to the face, the
derivative of the prescribed temperature along it ([`HeldValue`](@ref)).

The fields are constant; the struct is mutable so that every kernel, boundary
binding and callback of a solve holds a reference to it and not a copy of its
three materials.
"""
mutable struct FaceFrames{D,L,Mats<:Tuple,H}
    const frame::Vector{SMatrix{D,3,Float64,L}}
    const axes::Mats
    const held::H
end

FaceFrames(frame, axes) = FaceFrames(frame, axes, nothing)

"""
	ConvectedFrames{D,L,Mats,H,S}
	ConvectedFrames(reference, topology, geometry, axes, held, stretch)

The orientation of a material whose conductivity or gas transport laws differ
between its axes on a moving mesh of two dimensions whose cells are the solid's,
so that the material's frame turns and stretches with the mesh: `reference[f]` the 3 × 3
frame at the centre of face `f` of the reference mesh, `inverse[f]` the
inverse of `[t₀ c₀]` there (`t₀` the face's edge from its first node to its
second, `c₀` the vector from its owner's centre to its neighbour's, or to the
face's centre on a boundary face), `axes` and `held` as in
[`FaceFrames`](@ref), and `stretch` the stretch of the direction the section
does not resolve: `nothing` (none), a [`HoopStretch`](@ref) on a meridian
section, a [`DepthStretch`](@ref) on a planar section under a lateral law.

The frame at a face is the reference frame convected by the gradient of the
mesh map there, `F = [t c] [t₀ c₀]⁻¹` ([`face_map_gradient`](@ref)) in the
section and the stretch beside it, with the axis priority of
[`States.material_axes`](@ref): along the first axis exactly `F a₁`, so on a
face along the grain the frame's first axis is the face's own edge. The
residual forms it once per state, in [`derive!`](@ref) after the geometry,
into the derived state's buffer `frame`, which every reader of a face's frame
takes it from ([`FaceFrames`](@ref)'s readers, through the same accessor).
"""
struct ConvectedFrames{D,L,Mats<:Tuple,H,S}
    reference::Vector{SMatrix{3,3,Float64,9}}
    inverse::Vector{SMatrix{D,D,Float64,L}}
    axes::Mats
    held::H
    stretch::S
end

function ConvectedFrames(
    reference::Vector{SMatrix{3,3,Float64,9}},
    topo::MeshTopology{2},
    g::MeshGeometry{2,Float64},
    axes::Tuple,
    held,
    stretch,
)
    inverse = map(1:n_faces(topo)) do f
        o, nb = topo.faces[f].cells
        n₁, n₂ = topo.faces[f].nodes
        c = nb == 0 ? g.face_center[f] : g.cell_center[nb]
        inv(hcat(g.node_position[n₂] - g.node_position[n₁], c - g.cell_center[o]))
    end
    return ConvectedFrames(reference, inverse, axes, held, stretch)
end

"""
	HoopStretch(radius)

The stretch along the circumference at the faces of a meridian section whose
mesh moves with the solid: the radius of a face's centre over `radius[f]`, its
radius in the reference mesh; one at a face on the axis, where the frame's
in-plane rows do not depend on it.
"""
struct HoopStretch
    radius::Vector{Float64}
end

"""
	DepthStretch(measure)

The stretch of the depth of a planar section under a lateral shrinkage law:
`√(A/A₀)`, `A` the cross-section area of the state and `A₀ = measure` the mesh's
cross-section measure.
"""
struct DepthStretch
    measure::Float64
end

# The stretch of the direction the section does not resolve at face `f`.
@inline _out_of_plane(::Nothing, ds, g, f) = one(eltype(ds.T))
@inline function _out_of_plane(s::HoopStretch, ds, g, f)
    r₀ = @inbounds s.radius[f]
    r = @inbounds g.face_center[f][1]
    return r₀ > 0 ? r / r₀ : one(r)
end
@inline _out_of_plane(s::DepthStretch, ds, g, f) = sqrt(ds.A[] / s.measure)

"""
	face_map_gradient(p₁, p₂, c₁, c₂, inverse) -> SMatrix{2,2}

The gradient at a face of the map from the reference mesh to the current one:
`[t c] [t₀ c₀]⁻¹` with `t = p₂ − p₁` the face's edge between its two nodes and
`c = c₂ − c₁` the vector between its two cells' centres (its cell's centre and
its own centre on a boundary face), and `inverse` the inverse of the same
matrix in the reference mesh ([`ConvectedFrames`](@ref)). It maps the face's
reference edge to its edge exactly.
"""
@inline face_map_gradient(p₁, p₂, c₁, c₂, inverse) = hcat(p₂ - p₁, c₂ - c₁) * inverse

# The deformation gradient of the solid in the section, `F`, with the stretch
# `s` of the direction the section does not resolve.
@inline function _with_stretch(F::SMatrix{2,2}, s)
    z = zero(s)
    return SMatrix{3,3}(F[1, 1], F[2, 1], z, F[1, 2], F[2, 2], z, z, z, s)
end

# The in-plane rows of the convected frame at every face into the derived
# state's buffer.
function _convect!(
    ds::DerivedState,
    frames::ConvectedFrames,
    topo::MeshTopology{D},
) where {D}
    g = ds.geometry
    @inbounds for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        n₁, n₂ = topo.faces[f].nodes
        c = nb == 0 ? g.face_center[f] : g.cell_center[nb]
        F = face_map_gradient(
            g.node_position[n₁],
            g.node_position[n₂],
            g.cell_center[o],
            c,
            frames.inverse[f],
        )
        s = _out_of_plane(frames.stretch, ds, g, f)
        Q = material_axes(_with_stretch(F, s), frames.reference[f])
        P = Q[SOneTo(D), :]
        for k = 1:(3*D)
            ds.frame[k, f] = P[k]
        end
    end
    return nothing
end

_convected_rows(::ConvectedFrames{D}) where {D} = 3 * D

# The material's frames a kernel forms a face's tensor in: a fixed mesh's
# table or a moving mesh's convected frames.
const Frames = Union{FaceFrames,ConvectedFrames}

# The in-plane rows of the material's frame at face `f`: the table's entry for
# `FaceFrames`, the derived state's for `ConvectedFrames`.
@inline _frame(A::FaceFrames, ds, f) = @inbounds A.frame[f]
@inline _frame(::ConvectedFrames{D}, ds, f) where {D} =
    SMatrix{D,3}(ntuple(k -> (@inbounds ds.frame[k, f]), Val(3 * D)))

"""
	HeldFaces(conditions, index)

The boundary faces under a prescribed temperature: `conditions` the
`DirichletThermalBC` of each tag that holds one, `index[f]` the place of face
`f`'s condition in `conditions`, zero where face `f` is not one of them.
"""
struct HeldFaces{C<:Tuple}
    conditions::C
    index::Vector{Int}
end

"""
	held_faces(bc_set, topology) -> Union{HeldFaces,Nothing}

The faces of the boundary tags of `topology` under a prescribed temperature in
`bc_set` ([`HeldFaces`](@ref)); `nothing` where no tag is.
"""
function held_faces(bc_set, topo::MeshTopology)
    tags = [
        tag for tag in boundary_tags(topo) if
        thermal_condition(bc_set, tag) isa DirichletThermalBC
    ]
    isempty(tags) && return nothing
    index = zeros(Int, n_faces(topo))
    for (k, tag) in enumerate(tags), f in boundary_faces(topo, tag)
        index[f] = k
    end
    return HeldFaces(Tuple(thermal_condition(bc_set, tag) for tag in tags), index)
end

# Frames that hold faces under a prescribed temperature.
const HeldFrames = Union{
    FaceFrames{D,L,M,<:HeldFaces} where {D,L,M},
    ConvectedFrames{D,L,M,<:HeldFaces} where {D,L,M},
}

"""
	with_frames(kernel::ConductionKernel, frames) -> ConductionKernel

`kernel` forming each face's conductivity tensor from the frames `frames`;
`kernel` itself where `frames` is `nothing`. A table of frames
([`FaceFrames`](@ref)) goes to the conduction kernel of a fixed mesh of more
than one dimension, convected frames ([`ConvectedFrames`](@ref)) to that of a
moving mesh of two dimensions, either holding no frames, contact table or
mirror table yet (attach a mirror table after the frames,
[`with_mirror`](@ref)); any other is refused.
"""
with_frames(kernel::ConductionKernel, ::Nothing) = kernel
with_frames(k::ConductionKernel{Nothing,true,Nothing,Nothing}, frames::FaceFrames) =
    ConductionKernel{typeof(frames),true,Nothing}(k.d_floor, frames, nothing)
with_frames(k::ConductionKernel{Nothing,false,Nothing,Nothing}, frames::ConvectedFrames) =
    ConductionKernel{typeof(frames),false,Nothing}(k.d_floor, frames, nothing)
with_frames(::ConductionKernel, ::Frames) = throw(
    ArgumentError(
        "the material's frames are attached to the conduction kernel of a mesh of " *
        "more than one dimension that holds no frames, contact table or mirror table " *
        "yet: a table of frames to a fixed mesh's, convected frames to a moving one's",
    ),
)

"""
	axis_rows(kernels::Tuple) -> Int

The rows the contributions buffer keeps per cell for the conductivities along
the material axes: 3 where the conduction kernel holds the material's frames
([`FaceFrames`](@ref) or [`ConvectedFrames`](@ref)), 0 otherwise.
"""
axis_rows(kernels::Tuple) = _axis_rows(find_kernel(ConductionKernel, kernels))
_axis_rows(::Any) = 0
_axis_rows(::ConductionKernel{<:Frames}) = 3

"""
	axis_conductivities(frames, ds, i) -> SVector{3}
	axis_conductivities(frames, ξ::Tuple, T) -> SVector{3}
	axis_conductivities(c::Contributions, i) -> SVector{3}

The unfloored conductivities [W/(m·K)] of a cell along the three material
axes, each mixed by its axis's material (the `axes` of the frames `frames`,
[`FaceFrames`](@ref) or [`ConvectedFrames`](@ref)) at the
mixing fractions of the material along the first axis: of cell `i` of the
derived state `ds` at its trial temperature, the values the derived state's
scalar conductivity is formed from; of a cell of concentrations `ξ` at the
temperature `T`; or as the conduction kernel stored them in the contributions
`c`.
"""
@inline function axis_conductivities(frames::Frames, ds::DerivedState{NC}, i) where {NC}
    @inbounds begin
        Tt = ds.T_trial[i]
        ξ⁺ = ntuple(j -> ds.ξ⁺[j, i], Val(NC))
    end
    return axis_conductivities(frames, ξ⁺, Tt)
end
@inline function axis_conductivities(frames::Frames, ξ::Tuple, T)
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
    kernel::ConductionKernel{<:Frames},
    ds::DerivedState,
    topo::MeshTopology{D},
    material,
    t,
) where {D}
    g = ds.geometry
    frames = kernel.frames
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
    _oriented_gradients!(c, kernel, ds, topo, t)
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
    P = _frame(kernel.frames, ds, f)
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
# the axes read from the buffer; a cell with a held face fitted to second
# order at the time `t` (`_held_fit`).
function _oriented_gradients!(c, kernel, ds, topo::MeshTopology{D}, t) where {D}
    T = eltype(c.gradient)
    @inbounds for i = 1:n_cells(topo)
        M = zero(SMatrix{D,D,T})
        b = zero(SVector{D,T})
        if ds.active[i]
            M, b = _oriented_normal_equations(kernel, ds, topo, i, T, c)
            M += _regularization(M)
        end
        ∇T = abs(primal(det(M))) > 0 ? M \ b : zero(SVector{D,T})
        ∇T = _held_fit(kernel.frames.held, ∇T, kernel, c, ds, topo, i, t)
        for k = 1:D
            c.gradient[k, i] = ∇T[k]
        end
    end
    return nothing
end

# The gradient of live cell `i` where it has a held face, by least squares on
# a quadratic field about its centre (the gradient and the Hessian, the basis
# `(d, ½ d_a d_b)` with `d` in units of the distance `s` from the centre to a
# held face of the cell): its data each live face neighbour at its
# transmission image as the linear fit takes it (an insulating neighbour as
# the constraint row), a face that takes the mirror datum as the mirror image
# of the centre, and the prescribed temperature at the centre and at each node
# of every held face of the cell, weights `1/|d|²`. Exact for a quadratic
# field, so second order at the centre, where the linear fit, its data on one
# side of the cell, is first order. `∇T`, the linear fit, for a cell without a
# held face, or whose data do not determine a quadratic field (a column one
# cell wide, a box two cells wide, a dead neighbour): there the quadratic
# fit's normalized determinant `det M / (tr M / n)^n` (`n` its unknowns) is at
# or below GRADIENT_SPAN, and between that and GRADIENT_SUPPORT the gradient
# moves from the linear fit to the quadratic one by the linear fit's cubic
# smooth step, so it stays continuous in the conductivities.
@inline _held_fit(::Nothing, ∇T, kernel, c, ds, topo, i, t) = ∇T
function _held_fit(
    held::HeldFaces,
    ∇T,
    kernel,
    c,
    ds,
    topo::MeshTopology{D},
    i,
    t,
) where {D}
    s = _held_scale(held, kernel, ds, topo, i)
    s > 0 || return ∇T
    M, b = _held_normal_equations(held, kernel, c, ds, topo, i, s, eltype(∇T), t)
    x = _conditioning(M)
    primal(x) <= GRADIENT_SPAN && return ∇T
    q = M \ b
    g = SVector{D}(ntuple(k -> q[k] / s, Val(D)))
    primal(x) >= GRADIENT_SUPPORT && return g
    σ = _smooth_step((GRADIENT_SUPPORT - x) / (GRADIENT_SUPPORT - GRADIENT_SPAN))
    return g + σ * (∇T - g)
end

# The distance from the centre of live cell `i` to the centre of its first
# held face: the length of its quadratic fit's basis; zero where the cell is
# dead or has no held face.
@inline function _held_scale(held::HeldFaces, kernel, ds, topo, i)
    @inbounds ds.active[i] || return _no_scale(kernel, ds)
    g = ds.geometry
    for f in topo.cells[i].faces
        if @inbounds held.index[f] > 0
            Δ = _metric(kernel, g.face_center[f]) - _metric(kernel, g.cell_center[i])
            return sqrt(dot(Δ, Δ))
        end
    end
    return _no_scale(kernel, ds)
end

# The zero `_held_scale` returns, at the number type of the distances the
# kernel reads: plain on a fixed mesh, the state's on a moving one.
@inline _no_scale(kernel, ds) = 0.0
@inline _no_scale(::ConductionKernel{<:ConvectedFrames}, ds) = zero(eltype(ds.T))

# The normal matrix and right-hand side of the quadratic fit of live cell `i`,
# its basis of length `s`, element type `T`, at the time `t` (`_held_fit`).
function _held_normal_equations(
    held::HeldFaces,
    kernel,
    c,
    ds,
    topo::MeshTopology{D},
    i,
    s,
    ::Type{T},
    t,
) where {D,T}
    g = ds.geometry
    frames = kernel.frames
    x_i = _metric(kernel, g.cell_center[i])
    k_i = axis_conductivities(c, i)
    T_i = ds.T[i]
    M, b = _quadratic_zero(Val(D), T)
    for f in topo.cells[i].faces
        o, nb = topo.faces[f].cells
        j = o == i ? nb : o
        if j == 0
            if _mirrored(kernel.mirror, f)
                n = _metric(kernel, g.face_normal[f])
                d = 2 * dot(n, _metric(kernel, g.face_center[f]) - x_i) * n / s
                φ = _quadratic_terms(d)
                M += (φ * φ') / dot(d, d)
            elseif @inbounds held.index[f] > 0
                k = @inbounds held.index[f]
                x_f = _metric(kernel, g.face_center[f])
                M, b = _held_datum(M, b, held.conditions, k, x_f, x_i, s, T_i, t)
                for nd in topo.faces[f].nodes
                    x = _metric(kernel, g.node_position[nd])
                    M, b = _held_datum(M, b, held.conditions, k, x, x_i, s, T_i, t)
                end
            end
            continue
        end
        ds.active[j] || continue
        P = _frame(frames, ds, f)
        n = _metric(kernel, g.face_normal[f])
        Kn_i = _oriented_direction(P, k_i, n)
        Kn_j = _oriented_direction(P, axis_conductivities(c, j), n)
        a_j = dot(n, Kn_j)
        if primal(a_j) <= INSULATING_NEIGHBOUR * primal(dot(n, Kn_i))
            ee = dot(Kn_i, Kn_i)
            if primal(ee) > 0
                φ = _gradient_terms(Kn_i / sqrt(ee))
                M += φ * φ'
            end
            continue
        end
        x_j = _metric(kernel, g.cell_center[j])
        σ = dot(n, x_j - _metric(kernel, g.face_center[f]))
        d = (x_j - x_i + σ * (Kn_i - Kn_j) / a_j) / s
        φ = _quadratic_terms(d)
        w = 1 / dot(d, d)
        M += w * (φ * φ')
        b += w * (ds.T[j] - T_i) * φ
    end
    return M, b
end

# The quadratic fit's unknowns: the gradient, then the Hessian's distinct
# entries.
@inline _quadratic_zero(::Val{2}, ::Type{T}) where {T} =
    (zero(SMatrix{5,5,T}), zero(SVector{5,T}))
@inline _quadratic_zero(::Val{3}, ::Type{T}) where {T} =
    (zero(SMatrix{9,9,T}), zero(SVector{9,T}))
@inline _quadratic_terms(d::SVector{2}) =
    SVector(d[1], d[2], d[1]^2 / 2, d[1] * d[2], d[2]^2 / 2)
@inline _quadratic_terms(d::SVector{3}) = SVector(
    d[1],
    d[2],
    d[3],
    d[1]^2 / 2,
    d[1] * d[2],
    d[1] * d[3],
    d[2]^2 / 2,
    d[2] * d[3],
    d[3]^2 / 2,
)
# A row on the gradient alone: the constraint `e·∇T = 0`.
@inline _gradient_terms(e::SVector{2}) = (z = zero(eltype(e)); SVector(e[1], e[2], z, z, z))
@inline _gradient_terms(e::SVector{3}) =
    (z = zero(eltype(e)); SVector(e[1], e[2], e[3], z, z, z, z, z, z))

# The prescribed temperature of the `k`-th held condition at the boundary
# point `x` as a datum of the quadratic fit about `x_i`.
@inline function _held_datum(M, b, conditions, k, x, x_i, s, T_i, t)
    d = (x - x_i) / s
    φ = _quadratic_terms(d)
    w = 1 / dot(d, d)
    return M + w * (φ * φ'), b + w * (_held_temperature(conditions, k, x, t) - T_i) * φ
end

# The prescribed temperature of the `k`-th of the held conditions at the
# point `x` and the time `t`.
@inline _held_temperature(conditions::Tuple, k, x, t) =
    k == 1 ? _held_temperature(first(conditions), x, t) :
    _held_temperature(Base.tail(conditions), k - 1, x, t)
@inline _held_temperature(::Tuple{}, k, x, t) = NaN
@inline _held_temperature(bc::DirichletThermalBC, x, t) =
    evaluate_param(bind_face(bc, x, t).T, t)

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
    frames = kernel.frames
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
    P = _frame(kernel.frames, ds, f)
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
    kernel::ConductionKernel{<:Frames,F,C,Nothing},
    ds,
    topo::MeshTopology{D},
    i,
    ::Type{T},
) where {F,C,D,T} = _oriented_normal_equations(kernel, ds, topo, i, T, nothing)
@inline _normal_equations(
    kernel::ConductionKernel{<:Frames,F,C,Vector{Bool}},
    ds,
    topo::MeshTopology{D},
    i,
    ::Type{T},
) where {F,C,D,T} = _oriented_normal_equations(kernel, ds, topo, i, T, nothing)

# The normal conductivity `n·K·n` of boundary face `f`'s cell `i` and the cross
# part `t·∇T_i` of the flux conducted from the face into the cell, the cell's
# tensor formed in the frame of the face.
@inline function _boundary_conduction(
    A::Frames,
    c,
    ds,
    topo::MeshTopology{D},
    f,
    i,
    d,
) where {D}
    return _framed_conduction(A, cell_gradient(c, Val(D), i), c, ds, topo, f, i, d)
end

# The same with the cross part `t·∇T` read with the gradient `∇T`.
@inline function _framed_conduction(A::Frames, ∇T, c, ds, topo, f, i, d)
    g = ds.geometry
    n = _outward(topo, f, i) * g.face_normal[f]
    Kn = _oriented_direction(_frame(A, ds, f), axis_conductivities(c, i), n)
    k_n = dot(n, Kn)
    t = Kn - k_n * (g.face_center[f] - g.cell_center[i]) / d
    return k_n, dot(t, ∇T)
end

"""
	HeldValue(value, gradient)

A prescribed temperature bound at a boundary face of a kernel whose frames
hold faces under a prescribed temperature ([`FaceFrames`](@ref),
[`ConvectedFrames`](@ref)): its value
[K] at the face centre and the gradient [K/m] there of the prescribed field
(zero for a temperature uniform over its tag; for an [`AtFace`](@ref)
temperature, its derivatives in position by forward-mode differentiation, so
its function takes dual numbers).

At a face of the boundary held this way, the part of the conducted flux
tangential to the face, `t·∇T` with `t = K n − (n·K·n)(x_f − x_i)/d`, reads
the tangential part of this gradient, the derivative of the prescribed
temperature along the face, where elsewhere it reads the cell's gradient: the
flux depends on the state through the cell's temperature alone, and is exact
for a field linear in position. A face exposed by element death reads the
cell's gradient under any condition.
"""
struct HeldValue{T,G}
    value::T
    gradient::G
end

@inline Materials.evaluate_param(p::HeldValue, t) = p.value

# The gradient at the face centre `x` of a prescribed temperature: by forward
# differentiation of an `AtFace` function of position, zero where the
# temperature does not depend on position.
@inline _prescribed_gradient(p::AtFace, x::SVector, t) =
    ForwardDiff.gradient(y -> p.f(y, t), x)
@inline _prescribed_gradient(p, x::SVector{D}, t) where {D} = zero(SVector{D,Float64})

@inline function bound_condition(
    kernel::ThermalBoundaryKernel{<:Tuple,R,L,<:HeldFrames},
    x::DirichletThermalBC,
    ds,
    f,
    t,
) where {R,L}
    position = _face_position(kernel.fixed, ds.geometry.face_center[f])
    value = evaluate_param(bind_face(x, position, t).T, t)
    return DirichletThermalBC(HeldValue(value, _prescribed_gradient(x.T, position, t)))
end

# The outward flux conducted through face `f` of cell `i` at the prescribed
# temperature `T_b` of the bound condition `bc`: the two-point flux along the
# normal, and the cross part read at a held face of the boundary with the
# tangential gradient of the prescribed field, at a face element death
# exposed with the cell's gradient.
@inline function _held_flux(
    kernel,
    bc,
    c,
    ds,
    topo::MeshTopology{D},
    f,
    i,
    d,
    T_b,
) where {D}
    A = kernel.frames
    k, χ = if @inbounds A.held.index[f] > 0
        n = _outward(topo, f, i) * ds.geometry.face_normal[f]
        G = bc.T.gradient
        _framed_conduction(A, G - dot(n, G) * n, c, ds, topo, f, i, d)
    else
        _framed_conduction(A, cell_gradient(c, Val(D), i), c, ds, topo, f, i, d)
    end
    return k * (ds.T[i] - T_b) / d - χ
end

@inline function boundary_energy_flux(
    bc::DirichletThermalBC{<:HeldValue},
    f,
    kernel,
    c::Contributions,
    ds,
    topo,
    material,
    t,
)
    i, d = _boundary_cell(kernel, ds, topo, f)
    T_bc = evaluate_param(bc.T, t) + zero(eltype(ds.T))
    return _held_flux(kernel, bc, c, ds, topo, f, i, d, T_bc), T_bc
end

function conducted_flux(
    kernel::ThermalBoundaryKernel,
    bc::DirichletThermalBC{<:HeldValue},
    c::Contributions,
    ds,
    topo,
    f,
)
    i, d = _boundary_cell(kernel, ds, topo, f)
    return -_held_flux(kernel, bc, c, ds, topo, f, i, d, c.T_face[f])
end
