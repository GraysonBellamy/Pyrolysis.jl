# ============================================================================
# Gas transport with the material's frame at the faces
# ============================================================================

"""
	ALIGNED_TOLERANCE

How far, as the sine of an angle, `K n` may lie off the line a face's flux is
taken along for the face to count as K-orthogonal to round-off (`1e-10`); and
the share of a tensor's largest coefficient along the material axes below
which `|C n|` counts as no flux along the normal.
"""
const ALIGNED_TOLERANCE = 1e-10

# A gas transport kernel that holds the material's frames at the faces: a
# fixed mesh's table or a moving mesh's convected frames.
const FramedGasKernel{M,NC,NG} =
    GasTransportKernel{M,NC,NG,I,L,S,C,O,<:Frames} where {I,L,S,C,O}

"""
	transport_rows(kernels::Tuple) -> Int

The rows the contributions buffer keeps per cell for the gas transport
coefficients along the material axes: `3 (NG + 3)` where the gas transport
kernel holds the material's frames, [`FaceFrames`](@ref) or
[`ConvectedFrames`](@ref) (per axis the wall coefficient of each of the `NG`
gases, the molecular resistance, the Darcy mobility and the unfloored
conductivity), 0 otherwise.
"""
transport_rows(kernels::Tuple) = _transport_rows(find_kernel(GasTransportKernel, kernels))
_transport_rows(::Any) = 0
_transport_rows(::FramedGasKernel{M,NC,NG}) where {M,NC,NG} = 3 * (NG + 3)

"""
	axis_weights(frames, ds, f) -> SVector{3}

The squares `(p_a·n)²` of the parts of face `f`'s unit normal in the derived
state `ds` along the three material axes of the frames `frames`
([`FaceFrames`](@ref) or [`ConvectedFrames`](@ref)): the weights of a cell's
coefficients along the axes in its coefficient along the normal,
`n·C n = Σ_a c_a (p_a·n)²`. They sum to one for a normal in the mesh's
directions.
"""
@inline function axis_weights(frames::Frames, ds, f)
    s = _frame(frames, ds, f)' * ds.geometry.face_normal[f]
    return s .* s
end

# The wall coefficients of the kernel's gases, the molecular resistance and
# the Darcy mobility of a cell of positive-part concentrations `ξ⁺`, trial
# temperature `Tt` and porosity `φ` in `material`: what the derived state
# holds for its own material.
@inline function _coefficients_along(
    material,
    kernel::GasTransportKernel{M,NC,NG},
    ξ⁺,
    Tt,
    φ,
) where {M,NC,NG}
    co = transport_coefficients(ξ⁺, Tt, material, φ)
    K = SVector{NG}(ntuple(k -> co.K[kernel.indices[k]], Val(NG)))
    return (
        K = K,
        t = co.t,
        mob = co.κ / smooth_floor(material.gas_viscosity(Tt), MU_FLOOR),
    )
end

"""
	axis_coefficients(frames, kernel::GasTransportKernel, ds, i) -> NTuple{3}

The gas transport coefficients of cell `i` along each of the three material
axes, `(; K, t, mob)` per axis: the wall coefficients of the kernel's gases,
the molecular resistance and the Darcy mobility, each from the material along
that axis at the cell's positive-part concentrations, trial temperature and
porosity.
"""
@inline function axis_coefficients(
    frames::Frames,
    kernel::GasTransportKernel,
    ds::DerivedState{NC},
    i,
) where {NC}
    @inbounds begin
        Tt = ds.T_trial[i]
        ξ⁺ = ntuple(j -> ds.ξ⁺[j, i], Val(NC))
        φ = ds.φ[i]
    end
    axes = frames.axes
    return (
        _coefficients_along(axes[1], kernel, ξ⁺, Tt, φ),
        _coefficients_along(axes[2], kernel, ξ⁺, Tt, φ),
        _coefficients_along(axes[3], kernel, ξ⁺, Tt, φ),
    )
end

# The coefficients of every live cell along the material axes into the buffer.
function _axis_transport!(
    c::Contributions,
    frames::Frames,
    kernel::GasTransportKernel{M,NC,NG},
    ds,
    topo,
) where {M,NC,NG}
    R = NG + 3
    size(c.axis_transport) == (3R, n_cells(topo)) || throw(
        DimensionMismatch(
            "the contributions buffer holds no rows for the gas transport coefficients " *
            "along the material axes: Contributions{T}(...; transport_rows = $(3R))",
        ),
    )
    A = c.axis_transport
    @inbounds for i = 1:n_cells(topo)
        ds.active[i] || continue
        co = axis_coefficients(frames, kernel, ds, i)
        k = axis_conductivities(frames, ds, i)
        for a = 1:3
            r = (a - 1) * R
            ca = co[a]
            for m = 1:NG
                A[r+m, i] = ca.K[m]
            end
            A[r+NG+1, i] = ca.t
            A[r+NG+2, i] = ca.mob
            A[r+NG+3, i] = k[a]
        end
    end
    return nothing
end

# The coefficients of cell `i` along the normal of face `f`, from the buffer
# the residual filled or (`nothing`) from the derived state.
@inline function _face_pore(
    frames::Frames,
    c::Contributions,
    kernel::GasTransportKernel{M,NC,NG},
    ds,
    f,
    i,
) where {M,NC,NG}
    p = SVector{NG}(ntuple(k -> ds.p[kernel.indices[k], i], Val(NG)))
    w = axis_weights(frames, ds, f)
    R = NG + 3
    A = c.axis_transport
    K = SVector{NG}(
        ntuple(m -> w[1] * A[m, i] + w[2] * A[R+m, i] + w[3] * A[2R+m, i], Val(NG)),
    )
    t = w[1] * A[NG+1, i] + w[2] * A[R+NG+1, i] + w[3] * A[2R+NG+1, i]
    mob = w[1] * A[NG+2, i] + w[2] * A[R+NG+2, i] + w[3] * A[2R+NG+2, i]
    return p, (K = K, t = t, mob = mob)
end
@inline function _face_pore(
    frames::Frames,
    ::Nothing,
    kernel::GasTransportKernel{M,NC,NG},
    ds,
    f,
    i,
) where {M,NC,NG}
    p = SVector{NG}(ntuple(k -> ds.p[kernel.indices[k], i], Val(NG)))
    w = axis_weights(frames, ds, f)
    co = axis_coefficients(frames, kernel, ds, i)
    return p,
    (
        K = w[1] * co[1].K + w[2] * co[2].K + w[3] * co[3].K,
        t = w[1] * co[1].t + w[2] * co[2].t + w[3] * co[3].t,
        mob = w[1] * co[1].mob + w[2] * co[2].mob + w[3] * co[3].mob,
    )
end

# The conductivity of cell `i` along the normal of face `f`, smoothly floored
# after the sum over the axes.
@inline function _face_conductivity(
    frames::Frames,
    c::Contributions,
    kernel::GasTransportKernel{M,NC,NG},
    ds,
    f,
    i,
) where {M,NC,NG}
    w = axis_weights(frames, ds, f)
    R = NG + 3
    A = c.axis_transport
    return smooth_floor(
        w[1] * A[R, i] + w[2] * A[2R, i] + w[3] * A[3R, i],
        CONDUCTIVITY_FLOOR,
    )
end
@inline _face_conductivity(frames::Frames, ::Nothing, kernel, ds, f, i) = smooth_floor(
    dot(axis_weights(frames, ds, f), axis_conductivities(frames, ds, i)),
    CONDUCTIVITY_FLOOR,
)

# A boundary face's data with its weights along the material axes.
@inline _along_normal(frames::Frames, ds, f, data) =
    merge(data, (w = axis_weights(frames, ds, f),))

# At a face held at a prescribed temperature that exchanges gas, under frames
# that hold such faces: the cross part read with the tangential gradient of
# the prescribed temperature, as the thermal condition alone reads it.
@inline function _exchange_conduction(
    kernel::ThermalBoundaryKernel{<:Tuple,R,L,<:HeldFrames},
    thermal::DirichletThermalBC{<:HeldValue},
    c,
    ds,
    topo::MeshTopology{D},
    f,
    i,
    d,
) where {R,L,D}
    A = kernel.frames
    ∇T = if @inbounds A.held.index[f] > 0
        n = _outward(topo, f, i) * ds.geometry.face_normal[f]
        G = thermal.T.gradient
        G - dot(n, G) * n
    else
        cell_gradient(c, Val(D), i)
    end
    k_n, χ = _framed_conduction(A, ∇T, c, ds, topo, f, i, d)
    k = smooth_floor(k_n, CONDUCTIVITY_FLOOR)
    return k, ds.T[i] - χ * d / k
end

"""
	steady_direction(kernel::GasTransportKernel, geometry, topology) -> Bool

Whether the direction of `C n` at every face is the same at every state: true
without frames, and under frames where, at each face, the in-plane blocks of
the projectors of the groups of axes that share their gas transport laws
([`transport_groups`](@ref)), applied to the normal, are parallel or zero.
Where it is false the K-orthogonality defect of [`gas_orthogonality`](@ref)
changes with the ratio of the coefficients along the axes. False under
[`ConvectedFrames`](@ref): the frames turn with the faces of a moving mesh,
whose solve reads [`dropped_conductance`](@ref) at every accepted state.
"""
steady_direction(::GasTransportKernel, g, ::MeshTopology) = true
function steady_direction(
    kernel::GasTransportKernel{M,NC,NG,I,L,S,C,O,<:FaceFrames},
    g,
    topo::MeshTopology,
) where {M,NC,NG,I,L,S,C,O}
    frames = kernel.frames
    groups = transport_groups(frames.axes)
    for f = 1:n_faces(topo)
        P = frames.frame[f]
        n = map(primal, g.face_normal[f])
        first = nothing
        for group in groups
            v = sum(P[:, a] * dot(P[:, a], n) for a in group)
            s = sqrt(dot(v, v))
            s <= ALIGNED_TOLERANCE && continue
            first === nothing && (first = v / s; continue)
            off = v - dot(v, first) * first
            sqrt(dot(off, off)) <= ALIGNED_TOLERANCE * s || return false
        end
    end
    return true
end
steady_direction(
    ::GasTransportKernel{M,NC,NG,I,L,S,C,O,<:ConvectedFrames},
    g,
    ::MeshTopology,
) where {M,NC,NG,I,L,S,C,O} = false

# `C n` of the Darcy mobility's and the first gas's wall coefficient's tensor
# at face `f` for side `i`, each `Σ_a c_a p_a (p_a·n)` with the cell's
# coefficients along the axes. A tensor whose `C n` is at most
# ALIGNED_TOLERANCE of its largest coefficient along the axes carries nothing
# along the normal (an axis closed along it, seen through the round-off of the
# frame): its conormal is zero, and the side has no defect for it.
@inline function _conormals(frames::Frames, kernel, ds, f, i, n)
    co = axis_coefficients(frames, kernel, ds, i)
    P = _frame(frames, ds, f)
    s = P' * n
    mob = SVector(co[1].mob, co[2].mob, co[3].mob)
    wall = SVector(co[1].K[1], co[2].K[1], co[3].K[1])
    return _carried(P * (mob .* s), mob), _carried(P * (wall .* s), wall)
end
@inline function _carried(u, c)
    v = map(primal, u)
    return sqrt(dot(v, v)) > ALIGNED_TOLERANCE * maximum(map(primal, c)) ? u : zero(u)
end

# The Darcy mobility's and the first gas's wall coefficient's `C n` at face `f`
# for side `i`, as `_conormals` forms them, each with its tensor's conductance
# along the grain ([`dropped_conductance`](@ref)): the frame of the face is read
# here.
@inline function _conductances(frames::Frames, kernel, ds, f, i, n)
    co = axis_coefficients(frames, kernel, ds, i)
    P = _frame(frames, ds, f)
    s = P' * n
    mob = SVector(co[1].mob, co[2].mob, co[3].mob)
    wall = SVector(co[1].K[1], co[2].K[1], co[3].K[1])
    return (P * (mob .* s), _grain_coefficient(P, mob)),
    (P * (wall .* s), _grain_coefficient(P, wall))
end

# The conductance along the grain of the tensor `Σ_a c_a p_a p_aᵀ` whose axes
# have the parts `p_a` (the columns of `P`) in the mesh's directions: the grain
# is the first of the axes that has such a part, the one the frame is convected
# along first, and the conductance is the tensor's along that part's direction,
# which is `c_a` itself where the axis lies in the mesh's directions. On three
# dimensions the parts are the axes themselves and it is `c_1`.
@inline function _grain_coefficient(P::SMatrix{2,3}, c)
    w = map(primal, c)
    q = P[:, _grain_axis(P)]
    return sum(w[a] * dot(P[:, a], q)^2 for a = 1:3) / dot(q, q)
end
@inline _grain_coefficient(P::SMatrix{3,3}, c) = primal(c[1])
@inline _grain_axis(P::SMatrix{2,3}) =
    dot(P[:, 1], P[:, 1]) > ALIGNED_TOLERANCE ? 1 :
    dot(P[:, 2], P[:, 2]) > ALIGNED_TOLERANCE ? 2 : 3
