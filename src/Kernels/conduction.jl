# ============================================================================
# Conduction
# ============================================================================

# Smooth floor on the center-to-face distances, as a fraction of their
# reference values, so an inverted trial mesh keeps finite fluxes.
const DISTANCE_FLOOR_FRACTION = 1e-8

# The Tikhonov term of a cell's least-squares gradient where its neighbours'
# images do not span every direction (a column one cell wide, a cell beside
# dead ones, neighbour tensors that make the images collinear): the
# unresolved component of the gradient is then zero instead of undetermined.
# Its strength is GRADIENT_REGULARIZATION times the trace of the normal matrix
# M times a cubic smooth step of the normalized determinant
# x = det M / (tr M / D)^D, full at and below GRADIENT_SPAN and zero at and
# above GRADIENT_SUPPORT, so the gradient is continuous in the
# conductivities.
const GRADIENT_REGULARIZATION = 1e-8
const GRADIENT_SPAN = 1e-6
const GRADIENT_SUPPORT = 1e-4

# The normal conductivity of a face neighbour, relative to the cell's, at and
# below which the neighbour is insulating: its datum in the cell's gradient is
# the limit row (K_i n)·∇T = 0 of its transmission image.
const INSULATING_NEIGHBOUR = 1e-12

"""
	ConductionKernel{A,F,C} <: Kernel

Fourier conduction across the interior faces between live cells, with `d_o`,
`d_n` the distances of the owner's and the neighbour's centers from the face
along its normal and `δ = d_o + d_n`. On a line the face conductivity `k_f` is
the distance-weighted harmonic mean of the cells' unfloored conductivities with
the smooth face-mean guard and `q_f = −k_f (T_nb − T_o) / δ`, which vanishes
with either cell's conductivity.

On a mesh of more than one dimension every cell has the complete tensor
`K_i = k_i A_i`, `A_i` its dimensionless conductivity tensor (`tensor`, one
`SMatrix{D,D}` per cell, or `nothing` for the identity) and `k_i` its
unfloored effective conductivity; where `tensor` holds the material's frames
at the faces ([`FaceFrames`](@ref), attached by [`with_frames`](@ref)), the
cell's tensor at face `f` is the in-plane block `Σ_a k_{i,a} p_a p_aᵀ` of the
frame there, `k_{i,a}` its conductivities along the material axes, and both
cells of a face form theirs in that face's frame. The flux is the
transmission flux of the face, which carries a common temperature trace and a
common normal flux across it: with `a_i = n·K_i n`, `b_i = P K_i n`,
`P = I − n nᵀ` and `d` the vector between the cell centers,

	q_f = −a_f (T_nb − T_o) / δ − (b_f − a_f P d / δ)·∇T_f,
	a_f = δ a_o a_n / (d_o a_n + d_n a_o + η δ),
	b_f = (d_o a_n b_o + d_n a_o b_n) / (d_o a_n + d_n a_o + η δ),

`η` the face-mean guard and `∇T_f = (d_n ∇T_o + d_o ∇T_nb) / δ`, of which only
the tangential part enters. A cell's gradient `∇T_i` is the least-squares fit
over its live face neighbours, each taken at its transmission image through
the shared face `f`,

	d′ = (x_j − x_i) + (n·(x_j − x_f)) (K_i − K_j) n / (n·K_j n),

where a field affine on either side of the face, continuous in temperature and
normal flux across it, is affine as seen from cell `i`. A neighbour whose
normal conductivity is at most `INSULATING_NEIGHBOUR` times the cell's
contributes the limit of its image, the insulated-face row `(K_i n)·∇T = 0`
with unit weight.

The operator is exact for piecewise-affine fields across grid-fitted planar
interfaces wherever no cell's fit is regularized, its normalized determinant
at or above `GRADIENT_SUPPORT` (a uniform tensor's linear fields among them),
and second order on layered coefficients. It is not monotone for rotated
anisotropy: on unit squares at unit volumetric heat capacity an interior
cell's coefficients on the two diagonal neighbours across the cross coupling
are `−K₁₂/2`. Where the images miss a direction or barely span it, a Tikhonov
term that fades smoothly with the fit's conditioning makes the unresolved
component of the gradient small or zero ([`gradient_support`](@ref) counts
those cells). The flux goes to zero as either side's normal conductivity
vanishes. Every part is evaluated in every residual, so the Jacobian carries
the gradients and their images.

On a line the two forms are one: `n = ±1`, `a_i = k_i`, and there is no
tangential part.

`d_floor` holds the per-face floors of the two center-to-face distances. `F`
is whether the mesh has more than one dimension and every node pinned: its
metrics then do not depend on the state, and the kernel reads their plain
values under every derivative pass. `contact` holds, on a line with an
interface of finite contact conductance `h`, each face's contact resistance
`1/h` (zero on the other faces), the face conductivity `a_f` there being
[`face_conductivity`](@ref)'s; `nothing` otherwise. `mirror` flags the
boundary faces across which the solution is even (the faces of a symmetry
tag; see [`with_mirror`](@ref)), `nothing` where there are none.

A cell with a flagged face takes its mirror neighbour's datum in its fit: the
mirror image of the cell across the face, at `x_i + 2 d n` (`d` the
centre-to-face distance) with the cell's temperature, has `d′ = 2 d n` and a
zero right-hand side, and its weighted dyad `d′ d′ᵀ/|d′|²` is `n nᵀ`. That is
the zero-flux row `(K_i n)·∇T = 0` at unit weight wherever `n` is a principal
direction of `K_i`, which `setup` requires of every flagged face.
"""
struct ConductionKernel{A,F,C,M} <: Kernel
    d_floor::Vector{Float64}
    tensor::A
    contact::C
    mirror::M
end

# The kernel with no face taking the mirror datum.
ConductionKernel{A,F,C}(d_floor, tensor, contact) where {A,F,C} =
    ConductionKernel{A,F,C,Nothing}(d_floor, tensor, contact, nothing)

"""
	with_mirror(kernel::ConductionKernel, mirror) -> ConductionKernel

`kernel` with the boundary faces flagged in `mirror` (one `Bool` per face)
taking the mirror datum in their cells' gradient fits; `kernel` itself where
`mirror` is `nothing`.
"""
with_mirror(kernel::ConductionKernel, ::Nothing) = kernel
with_mirror(k::ConductionKernel{A,F,C}, mirror::Vector{Bool}) where {A,F,C} =
    ConductionKernel{A,F,C,Vector{Bool}}(k.d_floor, k.tensor, k.contact, mirror)

"""
	face_conductivity(contact, f, k_o, k_n, d_o, d_n)

The conductivity of face `f` between cells of conductivities `k_o`, `k_n` at
distances `d_o`, `d_n` from it: the guarded harmonic mean
`(d_o + d_n) k_o k_n / (d_o k_n + d_n k_o + η (d_o + d_n))`, and where the
face has a contact resistance `R = contact[f] > 0`, the series conductivity
`(d_o + d_n) k_o k_n / (d_o k_n + d_n k_o + η (d_o + d_n) + R k_o k_n)`, so
that the flux is `−(T_n − T_o)/(d_o/k_o + d_n/k_n + R)` (`η` the guard of
`guarded_harmonic_mean`).
"""
@inline face_conductivity(::Nothing, f, k_o, k_n, d_o, d_n) =
    guarded_harmonic_mean(k_o, k_n, d_o, d_n)
@inline function face_conductivity(contact::Vector{Float64}, f, k_o, k_n, d_o, d_n)
    R = @inbounds contact[f]
    R == 0 && return guarded_harmonic_mean(k_o, k_n, d_o, d_n)
    d = d_o + d_n
    return d * k_o * k_n / (d_o * k_n + d_n * k_o + FACE_MEAN_GUARD * d + R * k_o * k_n)
end

"""
	ConductionKernel(topology, geometry; tensor = nothing, contact = nothing)

The conduction kernel with distance floors taken from the reference
geometry; `tensor` gives each cell's dimensionless conductivity tensor on a
mesh of more than one dimension (`nothing`, the default, for the identity),
`contact` the faces' contact resistances on a line (refused on more
dimensions, where the gradient fits would have to treat such a face as a
boundary).
"""
function ConductionKernel(
    topo::MeshTopology{D},
    g::MeshGeometry;
    tensor = nothing,
    contact::Union{Nothing,Vector{Float64}} = nothing,
) where {D}
    d = zeros(n_faces(topo))
    for f = 1:n_faces(topo)
        o = topo.faces[f].cells[1]
        d[f] = DISTANCE_FLOOR_FRACTION * center_to_face_distance(g, topo, f, o)
    end
    if D == 1
        tensor === nothing ||
            throw(ArgumentError("a line's conductivity is the scalar of its cells"))
        return _line_kernel(d, contact)
    end
    contact === nothing || throw(
        ArgumentError(
            "a finite contact conductance is supported on a line only: on more " *
            "dimensions the gradient fits would have to treat the face as a boundary",
        ),
    )
    tensor === nothing &&
        return ConductionKernel{Nothing,is_fixed(topo),Nothing}(d, nothing, nothing)
    length(tensor) == n_cells(topo) || throw(DimensionMismatch("one tensor per cell"))
    for (i, Ki) in enumerate(tensor)
        Ki isa SMatrix{D,D} && issymmetric(Ki) && isposdef(Matrix(Ki)) || throw(
            ArgumentError(
                "the tensor of cell $i must be a symmetric positive-definite SMatrix",
            ),
        )
    end
    A = Vector{SMatrix{D,D,Float64,D * D}}(tensor)
    return ConductionKernel{typeof(A),is_fixed(topo),Nothing}(d, A, nothing)
end

# The kernel of a line, the type of its contact table a parameter of its own.
_line_kernel(d, contact::C) where {C} =
    ConductionKernel{Nothing,false,C}(d, nothing, contact)

# A metric of the mesh as the kernel reads it: its plain value where it does
# not depend on the state.
@inline _metric(::ConductionKernel{A,true}, x) where {A} = primal.(x)
@inline _metric(::ConductionKernel, x) = x

# Normal component n·K·n of a conductivity tensor at a face.
@inline normal_conductivity(K, n::SVector) = dot(n, K * n)

# The complete conductivity tensor of cell `i`, the identity's (`nothing`)
# times its unfloored conductivity, and its product with the face normal `n`.
@inline cell_tensor(::Nothing, ds, i) = ds.k_physical[i] * I
@inline cell_tensor(A::AbstractVector, ds, i) = ds.k_physical[i] * A[i]
@inline _flux_direction(::Nothing, ds, i, n) = ds.k_physical[i] * n
@inline _flux_direction(A::AbstractVector, ds, i, n) = ds.k_physical[i] * (A[i] * n)

"""
	cell_gradient(c, Val(D), i) -> SVector{D}

The least-squares temperature gradient of cell `i` that the conduction kernel
wrote into the contributions `c` (a mesh of more than one dimension).
"""
@inline cell_gradient(c::Contributions, ::Val{D}, i::Int) where {D} =
    SVector{D}(ntuple(k -> c.gradient[k, i], Val(D)))

function contribute!(
    c::Contributions,
    kernel::ConductionKernel,
    ds::DerivedState,
    topo::MeshTopology{D},
    material,
    t,
) where {D}
    g = ds.geometry
    _gradients!(c, kernel, ds, topo)
    @inbounds for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        (nb == 0 || !(ds.active[o] && ds.active[nb])) && continue
        floor = kernel.d_floor[f]
        d_o = smooth_floor(_metric(kernel, center_to_face_distance(g, topo, f, o)), floor)
        d_n = smooth_floor(_metric(kernel, center_to_face_distance(g, topo, f, nb)), floor)
        c.F_energy[f] += _face_flux(kernel, c, ds, g, Val(D), f, o, nb, d_o, d_n)
    end
    return c
end

# The transmission flux of the complete tensors on either side of the face:
# its normal part, and on more than one dimension its tangential part.
@inline function _face_flux(kernel, c, ds, g, ::Val{D}, f, o, nb, d_o, d_n) where {D}
    A = kernel.tensor
    n = _metric(kernel, g.face_normal[f])
    Kn_o, Kn_n = _flux_direction(A, ds, o, n), _flux_direction(A, ds, nb, n)
    a_o, a_n = dot(n, Kn_o), dot(n, Kn_n)
    δ = d_o + d_n
    a_f = face_conductivity(kernel.contact, f, a_o, a_n, d_o, d_n)
    q = -a_f * (ds.T[nb] - ds.T[o]) / δ
    D == 1 && return q
    b_o, b_n = Kn_o - a_o * n, Kn_n - a_n * n
    b_f =
        (d_o * a_n * b_o + d_n * a_o * b_n) / (d_o * a_n + d_n * a_o + FACE_MEAN_GUARD * δ)
    d = _metric(kernel, g.cell_center[nb]) - _metric(kernel, g.cell_center[o])
    r = d - dot(n, d) * n
    ∇T = (d_n * cell_gradient(c, Val(D), o) + d_o * cell_gradient(c, Val(D), nb)) / δ
    return q - dot(b_f - a_f * r / δ, ∇T)
end

# The least-squares gradient of every live cell over its live face
# neighbours' transmission images: (Σ w d′ d′ᵀ + R) ∇T = Σ w (T_j − T_i) d′,
# w = 1/|d′|², R the Tikhonov term. A line has no tangential direction and
# fits none.
@inline _gradients!(c, ::ConductionKernel, ds, ::MeshTopology{1}) = nothing
function _gradients!(c, kernel::ConductionKernel, ds, topo::MeshTopology{D}) where {D}
    T = eltype(c.gradient)
    @inbounds for i = 1:n_cells(topo)
        M = zero(SMatrix{D,D,T})
        b = zero(SVector{D,T})
        if ds.active[i]
            M, b = _normal_equations(kernel, ds, topo, i, T)
            M += _regularization(M)
        end
        ∇T = abs(primal(det(M))) > 0 ? M \ b : zero(SVector{D,T})
        for k = 1:D
            c.gradient[k, i] = ∇T[k]
        end
    end
    return nothing
end

# The normal matrix and right-hand side of live cell `i`'s fit, element type `T`.
@inline function _normal_equations(
    kernel,
    ds,
    topo::MeshTopology{D},
    i,
    ::Type{T},
) where {D,T}
    M = zero(SMatrix{D,D,T})
    b = zero(SVector{D,T})
    for f in topo.cells[i].faces
        o, nb = topo.faces[f].cells
        j = o == i ? nb : o
        (j == 0 || !ds.active[j]) && continue
        Mj, bj = _datum(kernel, ds, f, i, j)
        M += Mj
        b += bj
    end
    return M, b
end

# The normal matrix and right-hand side of live cell `i`'s fit where faces
# take the mirror datum: a flagged boundary face adds its mirror neighbour's
# `n nᵀ`, with no right-hand side.
@inline function _normal_equations(
    kernel::ConductionKernel{A,F,C,Vector{Bool}},
    ds,
    topo::MeshTopology{D},
    i,
    ::Type{T},
) where {A,F,C,D,T}
    M = zero(SMatrix{D,D,T})
    b = zero(SVector{D,T})
    for f in topo.cells[i].faces
        o, nb = topo.faces[f].cells
        j = o == i ? nb : o
        if j == 0
            kernel.mirror[f] || continue
            n = _metric(kernel, ds.geometry.face_normal[f])
            M += n * n'
            continue
        end
        ds.active[j] || continue
        Mj, bj = _datum(kernel, ds, f, i, j)
        M += Mj
        b += bj
    end
    return M, b
end

# The term of face neighbour `j` across face `f` in cell `i`'s fit: its
# transmission image, or the insulated-face row where it does not conduct
# normal to the face (none if neither cell does), the branch chosen on the
# plain values so that every derivative pass differentiates the plain one.
@inline function _datum(kernel, ds, f, i, j)
    g, A = ds.geometry, kernel.tensor
    n = _metric(kernel, g.face_normal[f])
    Kn_i, Kn_j = _flux_direction(A, ds, i, n), _flux_direction(A, ds, j, n)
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

# The normalized determinant det M / (tr M / D)^D of a normal matrix: 1 for
# neighbours spread evenly over every direction, 0 where they miss one.
@inline function _conditioning(M::SMatrix{D,D}) where {D}
    t = tr(M)
    return primal(t) > 0 ? det(M) / (t / D)^D : zero(t)
end

# The Tikhonov term of a normal matrix, on its own values and derivatives; the
# step's branch from the plain values.
@inline function _regularization(M::SMatrix)
    x = _conditioning(M)
    (primal(tr(M)) <= 0 || primal(x) >= GRADIENT_SUPPORT) && return zero(M)
    σ =
        primal(x) <= GRADIENT_SPAN ? one(x) :
        _smooth_step((GRADIENT_SUPPORT - x) / (GRADIENT_SUPPORT - GRADIENT_SPAN))
    return GRADIENT_REGULARIZATION * tr(M) * σ * I
end
@inline _smooth_step(s) = s * s * (3 - 2s)

"""
	gradient_support(kernel::ConductionKernel, ds, topology) -> (; cells, worst)

The live cells whose least-squares gradient is a regularized fit, and so not
exact for piecewise-affine fields: `cells` counts those whose normal matrix
has a normalized determinant `det M / (tr M / D)^D` below `GRADIENT_SUPPORT`,
where the Tikhonov term starts, and `worst` is the smallest normalized
determinant over the live cells (`NaN` on a line or without live cells),
at the plain derived state `ds`.
"""
gradient_support(::ConductionKernel, ds, ::MeshTopology{1}) = (cells = 0, worst = NaN)
function gradient_support(kernel::ConductionKernel, ds, topo::MeshTopology)
    cells, worst = 0, NaN
    for i = 1:n_cells(topo)
        ds.active[i] || continue
        M, _ = _normal_equations(kernel, ds, topo, i, eltype(ds.T))
        x = primal(_conditioning(M))
        cells += x < GRADIENT_SUPPORT
        worst = isnan(worst) ? x : min(worst, x)
    end
    return (; cells, worst)
end
