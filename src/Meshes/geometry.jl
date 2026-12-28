# ============================================================================
# Per-step metric buffers
# ============================================================================

"""
	MeshGeometry{D,T}

The metrics of a mesh at one set of node positions: node positions, face
areas, unit face normals, face centers and sweep vectors, cell volumes and
cell centers, and the cells' lumped corner volumes. The element type `T` follows the
positions, so a dual-number state carries geometry sensitivities.
[`geometry!`](@ref) is the only writer.

`face_sweep[q, f]` is `∫_f N_q n dA` for the `q`-th node of face `f`, with
`N_q` the node's shape function on the face: the rate at which the face
sweeps volume along its normal per unit velocity of that node, so a face
moving with node velocities `w` sweeps `Σ_q face_sweep[q, f] · w_q`, and the
sweep vectors of a face sum to its area vector `A_f n_f`.
`cell_node_volume[a, i]` is `∫_i N_a dV` for the `a`-th node of cell `i`: a
node's lumped volume is the sum over the cells around it, or over the live
ones.

Volumes are signed: an inverted trial mesh yields a non-positive volume, which
the state mapping floors for evaluation. The admissibility check reads no
volume: it reads the Jacobian determinants at the cells' corners
([`invalid_corner`](@ref)).
"""
struct MeshGeometry{D,T}
    node_position::Vector{SVector{D,T}}
    face_area::Vector{T}
    face_normal::Vector{SVector{D,T}}
    face_center::Vector{SVector{D,T}}
    face_sweep::Matrix{SVector{D,T}}
    cell_volume::Vector{T}
    cell_center::Vector{SVector{D,T}}
    cell_node_volume::Matrix{T}
end

"""
	MeshGeometry{T}(topology) -> MeshGeometry{D,T}

Zero-filled metric buffers sized for `topology`.
"""
function MeshGeometry{T}(
    topo::MeshTopology{D,C,<:Face{D,K},<:Cell{D,F,KC}},
) where {T,D,C,K,F,KC}
    z = zero(SVector{D,T})
    return MeshGeometry{D,T}(
        fill(z, n_nodes(topo)),
        zeros(T, n_faces(topo)),
        fill(z, n_faces(topo)),
        fill(z, n_faces(topo)),
        fill(z, K, n_faces(topo)),
        zeros(T, n_cells(topo)),
        fill(z, n_cells(topo)),
        zeros(T, KC, n_cells(topo)),
    )
end

# The two-point Gauss–Legendre abscissae on [0, 1], each of weight 1/2: exact
# for polynomials of degree three in each variable, which covers every
# integrand of the multilinear cells below.
const _GAUSS = ((1 - 1 / sqrt(3)) / 2, (1 + 1 / sqrt(3)) / 2)

"""
	geometry!(g::MeshGeometry{1}, x, A, topology::MeshTopology{1}) -> g

Compute every metric of a 1D mesh from the node positions `x` (one scalar per
node) and the cross-section measure `A`. Face areas and cell volumes follow
the coordinate system; cell centers are the midpoints of their two nodes;
face normals point from owner to neighbour, out of the domain on the boundary.
A face's sweep vector is its area vector; a cell's corner volumes integrate
its two linear shape functions over the shell volume.
"""
function geometry!(
    g::MeshGeometry{1,T},
    x::AbstractVector,
    A,
    topo::MeshTopology{1},
) where {T}
    coords = topo.coordinates
    @inbounds for n = 1:n_nodes(topo)
        g.node_position[n] = SVector{1,T}(x[n])
    end
    @inbounds for f = 1:n_faces(topo)
        face = topo.faces[f]
        node = face.nodes[1]
        r = x[node]
        owner = face.cells[1]
        # The owner's upper node is this face when the owner lies below it.
        outward = topo.cells[owner].nodes[2] == node
        g.face_center[f] = SVector{1,T}(r)
        g.face_area[f] = face_area(coords, r, A)
        g.face_normal[f] = SVector{1,T}(outward ? one(T) : -one(T))
        g.face_sweep[1, f] = g.face_area[f] * g.face_normal[f]
    end
    @inbounds for i = 1:n_cells(topo)
        n0, n1 = topo.cells[i].nodes
        r0, r1 = x[n0], x[n1]
        g.cell_volume[i] = shell_volume(coords, r0, r1, A)
        g.cell_center[i] = SVector{1,T}((r0 + r1) / 2)
        # dV = a(r) dr with a the face area at r, of degree two at most.
        W0, W1 = zero(T), zero(T)
        for ξ in _GAUSS
            dV = (r1 - r0) * face_area(coords, r0 + ξ * (r1 - r0), A) / 2
            W0 += (1 - ξ) * dV
            W1 += ξ * dV
        end
        g.cell_node_volume[1, i] = W0
        g.cell_node_volume[2, i] = W1
    end
    return g
end

# ============================================================================
# Quadrilaterals and hexahedra
# ============================================================================

# Corner `a` of the reference cell [0, 1]^D in tensor order, the first axis
# fastest: the bits of `a − 1`.
@inline _corner(a::Int, k::Int) = ((a - 1) >> (k - 1)) & 1

# The multilinear shape functions of the 2^D corners at the reference point ξ
# and their gradients (one row per corner).
@inline function _shape(ξ::SVector{D}) where {D}
    K = 1 << D
    N = SVector{K}(
        ntuple(a -> prod(ntuple(k -> _corner(a, k) == 1 ? ξ[k] : 1 - ξ[k], Val(D))), K),
    )
    dN = SMatrix{K,D}(
        ntuple(K * D) do e
            a, l = (e - 1) % K + 1, (e - 1) ÷ K + 1
            s = _corner(a, l) == 1 ? 1 : -1
            s * prod(
                ntuple(k -> k == l ? 1.0 : (_corner(a, k) == 1 ? ξ[k] : 1 - ξ[k]), Val(D)),
            )
        end,
    )
    return N, dN
end

# The 2^D Gauss points of the reference cell, each of weight 1/2^D.
@inline _gauss_points(::Val{D}) where {D} =
    ntuple(q -> SVector{D}(ntuple(k -> _GAUSS[_corner(q, k)+1], Val(D))), 1 << D)

# The rotation that turns a 2D edge's tangent into its area vector: the edge's
# tangent crossed with the out-of-plane unit vector.
@inline _rot(v::SVector{2}) = SVector(v[2], -v[1])

# The sweep vectors ∫_f N_q n dA of a straight edge, each half its area vector.
@inline function _face_sweeps(p::NTuple{2,SVector{2,T}}) where {T}
    S = _rot(p[2] - p[1]) / 2
    return (S, S)
end

# The sweep vectors of a bilinear quadrilateral face with corners in tensor
# order: ∫∫ N_q (∂x/∂s × ∂x/∂t) ds dt by Gauss, exact for the degree-two
# integrand.
@inline function _face_sweeps(p::NTuple{4,SVector{3,T}}) where {T}
    z = zero(SVector{3,T})
    s = (z, z, z, z)
    for ξ in _gauss_points(Val(2))
        N, dN = _shape(ξ)
        xs = p[1] * dN[1, 1] + p[2] * dN[2, 1] + p[3] * dN[3, 1] + p[4] * dN[4, 1]
        xt = p[1] * dN[1, 2] + p[2] * dN[2, 2] + p[3] * dN[3, 2] + p[4] * dN[4, 2]
        S = cross(xs, xt) / 4
        s = let s = s
            ntuple(q -> s[q] + N[q] * S, Val(4))
        end
    end
    return s
end

# The fraction of a mesh's reference length that sizes the floors of a
# collapsed face or cell of a mesh of quadrilaterals or hexahedra: a face's
# area vector is floored at the length (LENGTH_FLOOR_FRACTION h)^(D − 1), and
# a cell's centre is guarded within 2 LENGTH_FLOOR_FRACTION h^D of a zero
# volume, `h` the reference length.
const LENGTH_FLOOR_FRACTION = 1e-8

# The area, the normal and the centre of a face whose area vector `S` (the sum
# of its sweep vectors `s`, its nodes at `p`) is shorter than the floor:
# `√(smooth_floor(S · S, floor2))` for the area, so the normal `S / a` shrinks
# smoothly to the zero vector, and the centre moved toward the mean of the
# nodes by the weight `1 − S · S / a²`, all three continuously differentiable
# through the join. Kept out of line, so that the metric of a face above the
# floor compiles as it would without the floor.
@noinline function _collapsed_face(s, p, S, floor2)
    a2 = dot(S, S)
    a = sqrt(smooth_floor(a2, floor2))
    nf = S / a
    c = zero(nf)
    for q in eachindex(s)
        c += dot(nf, s[q]) * p[q]
    end
    return a, nf, c / a + (1 - a2 / (a * a)) * (sum(p) / length(p))
end

# The centre of a cell with moment `m`, volume `V` and corners `p` within `2φ`
# of a zero volume: the corners' mean plus the offset `m − V x̄` times the odd
# cubic that equals `1/V` in value and slope at `|V| = 2φ`, so the centre is
# the corners' mean at `V = 0` and continuously differentiable through the
# join. Kept out of line, as the face's.
@noinline function _collapsed_centre(m, V, p, φ)
    x̄ = sum(p) / length(p)
    r = V / (2 * φ^2) - V^3 / (16 * φ^4)
    return x̄ + (m - V * x̄) * r
end

# The extensive metrics of a mesh of quadrilaterals or hexahedra computed per
# unit cross-section measure, times the measure `Θ`: face areas, sweep
# vectors, cell volumes and corner volumes. Kept out of line, so that the
# metric of a mesh of unit measure compiles as it would without it.
@noinline function _scale_measure!(g::MeshGeometry, Θ)
    g.face_area .*= Θ
    g.face_sweep .*= Θ
    g.cell_volume .*= Θ
    g.cell_node_volume .*= Θ
    return g
end

"""
	geometry!(g::MeshGeometry{D}, x, A, topology::MeshTopology{D}) -> g    (D = 2, 3)

Compute every metric of a planar mesh of quadrilaterals or hexahedra from the
node positions `x` (the flat vector of the `D` coordinates of every node in turn).
Each face's sweep vectors are exact integrals over its straight or bilinear
surface; its area vector is their sum, its area the vector's length, its
normal the vector over the area (owner to neighbour by the topology's node
order) and its center the normal-weighted mean of its nodes, the centroid of
a planar face. Cell volumes follow from the divergence identity over the
sweep vectors, `Vᵢ = (1/D) Σ_f σ_f Σ_q x_q · s_{q,f}`; cell centroids and
lumped corner volumes from Gauss quadrature of the multilinear map, exact for
these integrands. The areas, sweep vectors, volumes and corner volumes are
those of the section times the cross-section measure `A` (its plain value; a
depth that follows a lateral shrinkage law is a [`LateralMeasure`](@ref), whose
method carries its derivatives), the depth [m] of a mesh of
quadrilaterals and 1 for hexahedra; normals and centres do not depend on it.

A trial state can collapse a face or a cell. With `ℓ` the mesh's reference
length times `LENGTH_FLOOR_FRACTION`, a face whose area `a` per unit measure has
`a² < 2 ℓ^(2(D−1))` takes the area `√(smooth_floor(S · S, ℓ^(2(D−1))))`, at
least `ℓ^(D−1)`, so its normal `S / a` shrinks smoothly to the zero vector and
its center moves to the mean of its nodes by the weight `1 − S · S / a²`. A
cell whose volume per unit measure lies within `2 LENGTH_FLOOR_FRACTION h^D`
of zero (`h` the reference length) takes the guarded centroid that equals the corners' mean at
zero volume. Every metric is then finite and continuously differentiable in
the node positions; above the floors each is the expression stated first.
"""
function geometry!(
    g::MeshGeometry{D,T},
    x::AbstractVector,
    A,
    topo::MeshTopology{D},
) where {D,T}
    h = topo.reference_length
    floor2 = (LENGTH_FLOOR_FRACTION * h)^(2 * (D - 1))
    φ = LENGTH_FLOOR_FRACTION * h^D
    @inbounds for n = 1:n_nodes(topo)
        g.node_position[n] = SVector{D,T}(ntuple(k -> x[D*(n-1)+k], Val(D)))
    end
    @inbounds for f = 1:n_faces(topo)
        p = map(n -> g.node_position[n], topo.faces[f].nodes)
        s = _face_sweeps(p)
        S = sum(s)
        a = norm(S)
        nf = S / a
        g.face_area[f] = a
        g.face_normal[f] = nf
        c = zero(SVector{D,T})
        for q in eachindex(s)
            g.face_sweep[q, f] = s[q]
            c += dot(nf, s[q]) * p[q]
        end
        g.face_center[f] = c / a
        if !(primal(a) * primal(a) >= 2 * floor2)
            g.face_area[f], g.face_normal[f], g.face_center[f] =
                _collapsed_face(s, p, S, floor2)
        end
    end
    @inbounds for i = 1:n_cells(topo)
        cell = topo.cells[i]
        V = zero(T)
        for f in cell.faces
            σ = topo.faces[f].cells[1] == i ? 1 : -1
            nodes = topo.faces[f].nodes
            for q in eachindex(nodes)
                V += σ * dot(g.node_position[nodes[q]], g.face_sweep[q, f])
            end
        end
        V /= D
        g.cell_volume[i] = V
        p = map(n -> g.node_position[n], cell.nodes)
        m = zero(SVector{D,T})
        for a in eachindex(p)
            g.cell_node_volume[a, i] = zero(T)
        end
        for ξ in _gauss_points(Val(D))
            N, dN = _shape(ξ)
            J = sum(p[a] * dN[a, :]' for a in eachindex(p))
            dV = det(J) / (1 << D)
            m += dV * sum(N[a] * p[a] for a in eachindex(p))
            for a in eachindex(p)
                g.cell_node_volume[a, i] += N[a] * dV
            end
        end
        g.cell_center[i] = m / V
        abs(primal(V)) >= 2φ || (g.cell_center[i] = _collapsed_centre(m, V, p, φ))
    end
    Θ = primal(A)
    Θ == 1 || _scale_measure!(g, Θ)
    return g
end

"""
	LateralMeasure{T}

The depth of a planar mesh of quadrilaterals whose cross section follows a lateral
shrinkage law: `Θ₀ √(A/Θ₀)`, with `Θ₀` (`reference`) the mesh's depth at the start
and `A` (`area`) the cross-section area of the state, whose ratio to `Θ₀` is the
law's. The depth is the square root of the ratio because the section's lateral
direction takes the other half of the law's strain.
"""
struct LateralMeasure{T}
    reference::Float64
    area::T
end

"""
	lateral_measure(topology, A)

The cross-section measure the metrics of `topology` take where the cross-section
area `A` is an unknown of the state: `A` itself on a line, the depth of a
[`LateralMeasure`](@ref) on a planar mesh of quadrilaterals, and the wedge angle
of a meridian section, which the law leaves: the radii carry its lateral strain.
"""
@inline lateral_measure(::MeshTopology{1}, A) = A
@inline lateral_measure(topo::MeshTopology{2,Planar}, A) =
    LateralMeasure(topo.cross_section, A)
@inline lateral_measure(topo::MeridianTopology, A) = topo.cross_section

"""
	measure_value(measure)

The value of a cross-section measure: the depth of a [`LateralMeasure`](@ref), or
the number itself.
"""
@inline measure_value(m::LateralMeasure) = m.reference * sqrt(m.area / m.reference)
@inline measure_value(A::Real) = A

"""
	geometry!(g::MeshGeometry{2}, x, m::LateralMeasure, topology::MeshTopology{2,Planar}) -> g

The metrics of a planar mesh of quadrilaterals whose depth follows a lateral
shrinkage law: those of unit depth, times the depth `m` at the area's number type,
so that the areas, sweep vectors, volumes and corner volumes carry the area's
derivatives.
"""
function geometry!(
    g::MeshGeometry{2,T},
    x::AbstractVector,
    m::LateralMeasure,
    topo::MeshTopology{2,Planar},
) where {T}
    geometry!(g, x, 1.0, topo)
    _scale_measure!(g, measure_value(m))
    return g
end

"""
	geometry!(g::MeshGeometry{2}, x, A, topology::MeshTopology{2,Cylindrical}) -> g

Compute every metric of a meridian section from the node positions `x = (r, z)`
of every node in turn, the section revolved about the axis `r = 0` over the
wedge angle `A` (its plain value). A face is the surface its straight edge
sweeps: with `E` the edge's area vector in the section (the edge rotated, of
length `L`) and `r₁`, `r₂` its nodes' radii, its normal is `E / L`, its centre
the edge's midpoint, its area `A L (r₁ + r₂)/2` and its sweep vectors
`A (r₁/3 + r₂/6) E` and `A (r₁/6 + r₂/3) E`, the integrals `∫ N_q n dA` with
`dA = A r ds`. A face on the axis has zero area and zero sweep vectors and the
normal of its edge. A cell's volume follows from the divergence identity in
three dimensions, `Vᵢ = (1/3) Σ_f σ_f Σ_q x_q · s_{q,f}`, so its rate of change
is the sweep of its faces; its corner volumes are `A ∫ N_a r dA` by Gauss
quadrature, exact for the integrand; its centre is the centroid of its section,
not weighted by the radius.

A trial state can collapse a face or a cell. With `ℓ` the mesh's reference
length times `LENGTH_FLOOR_FRACTION`, an edge with `L² < 2 ℓ²` takes the length
`√(smooth_floor(E · E, ℓ²))`, at least `ℓ`, so its normal `E / L` shrinks
smoothly to the zero vector; a cell whose section area lies within
`2 LENGTH_FLOOR_FRACTION h²` of zero (`h` the reference length) takes the
guarded centroid that equals the corners' mean at zero area. Every metric is
then finite and continuously differentiable in the node positions; above the
floors each is the expression stated first.
"""
function geometry!(
    g::MeshGeometry{2,T},
    x::AbstractVector,
    A,
    topo::MeshTopology{2,Cylindrical},
) where {T}
    Θ = primal(A)
    h = topo.reference_length
    floor2 = (LENGTH_FLOOR_FRACTION * h)^2
    φ = LENGTH_FLOOR_FRACTION * h^2
    @inbounds for n = 1:n_nodes(topo)
        g.node_position[n] = SVector{2,T}(x[2*(n-1)+1], x[2*(n-1)+2])
    end
    @inbounds for f = 1:n_faces(topo)
        n1, n2 = topo.faces[f].nodes
        p1, p2 = g.node_position[n1], g.node_position[n2]
        E = _rot(p2 - p1)
        e2 = dot(E, E)
        L = primal(e2) >= 2 * floor2 ? norm(E) : sqrt(smooth_floor(e2, floor2))
        g.face_area[f] = Θ * L * ((p1[1] + p2[1]) / 2)
        g.face_normal[f] = E / L
        g.face_center[f] = (p1 + p2) / 2
        g.face_sweep[1, f] = (Θ * (p1[1] / 3 + p2[1] / 6)) * E
        g.face_sweep[2, f] = (Θ * (p1[1] / 6 + p2[1] / 3)) * E
    end
    @inbounds for i = 1:n_cells(topo)
        cell = topo.cells[i]
        V = zero(T)
        for f in cell.faces
            σ = topo.faces[f].cells[1] == i ? 1 : -1
            nodes = topo.faces[f].nodes
            for q in eachindex(nodes)
                V += σ * dot(g.node_position[nodes[q]], g.face_sweep[q, f])
            end
        end
        V /= 3
        g.cell_volume[i] = V
        p = map(n -> g.node_position[n], cell.nodes)
        m = zero(SVector{2,T})
        Ω = zero(T)
        for a in eachindex(p)
            g.cell_node_volume[a, i] = zero(T)
        end
        for ξ in _gauss_points(Val(2))
            N, dN = _shape(ξ)
            J = sum(p[a] * dN[a, :]' for a in eachindex(p))
            dA = det(J) / 4
            xq = sum(N[a] * p[a] for a in eachindex(p))
            Ω += dA
            m += dA * xq
            for a in eachindex(p)
                g.cell_node_volume[a, i] += N[a] * (Θ * xq[1] * dA)
            end
        end
        g.cell_center[i] = m / Ω
        abs(primal(Ω)) >= 2φ || (g.cell_center[i] = _collapsed_centre(m, Ω, p, φ))
    end
    return g
end

"""
	cell_volume_quadrature(p) -> V

The volume `∫ det J` of the multilinear cell with corners `p` in tensor order,
by Gauss quadrature of the map's Jacobian: a path independent of the face
sweep vectors, for checking them.
"""
function cell_volume_quadrature(p::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T}
    V = zero(T)
    for ξ in _gauss_points(Val(D))
        _, dN = _shape(ξ)
        J = sum(p[a] * dN[a, :]' for a in eachindex(p))
        V += det(J) / (1 << D)
    end
    return V
end

# ============================================================================
# Validity and extents of a cell
# ============================================================================

"""
	corner_jacobians(p) -> NTuple

The Jacobian determinant of the multilinear map of the cell with corners `p`
(`SVector{D}` each, in the tensor order of the reference cell, the first
axis fastest) at each of its `2^D` corners: column `k` of the Jacobian at a
corner is the edge from the corner without to the corner with axis `k` set.
On a line both values are `x₁ − x₀`. On a quadrilateral the determinant is
affine in each reference coordinate, so the four corners bound it over the
whole cell; on a hexahedron the eight corners do not.
"""
@inline function corner_jacobians(p::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T}
    return ntuple(Val(length(p))) do a
        J = SMatrix{D,D,T}(ntuple(Val(D * D)) do e
            r, k = (e - 1) % D + 1, (e - 1) ÷ D + 1
            lo = a - (_corner(a, k) << (k - 1))
            p[lo+(1<<(k-1))][r] - p[lo][r]
        end)
        det(J)
    end
end

"""
	invalid_corner(p) -> Int

The first corner of the cell with corners `p` ([`corner_jacobians`](@ref))
at which the Jacobian determinant of its map is not positive, zero where
every corner's is. Zero exactly where the map of a line's cell or of a
quadrilateral is invertible and keeps its orientation; a hexahedron with no
invalid corner may still fold inside.
"""
@inline function invalid_corner(p::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T}
    J = corner_jacobians(p)
    for a in eachindex(J)
        J[a] > 0 || return a
    end
    return 0
end

"""
	cell_valid(p) -> Bool

Whether the cell with corners `p` has a positive Jacobian determinant at
every corner ([`invalid_corner`](@ref)).
"""
@inline cell_valid(p::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T} =
    invalid_corner(p) == 0

"""
	corner_fraction(p) -> Real

The smallest Jacobian determinant of the cell with corners `p` at its corners
([`corner_jacobians`](@ref)), as a fraction of their mean: one on a line's cell
and on a parallelogram, zero where the map is singular at a corner, negative
beyond it. A cell that shrinks alike throughout keeps its fraction; one of two
sides `h₁ ≤ h₂` apart along parallel columns has `2 h₁/(h₁ + h₂)`. A cell turned
inside out at every corner reads at least one, the largest in magnitude of its
determinants over their mean: [`invalid_corner`](@ref) tells it from a valid cell.
"""
@inline function corner_fraction(p::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T}
    J = corner_jacobians(p)
    return minimum(J) / (sum(J) / length(J))
end

# The area vector of side `s ∈ (0, 1)` of axis `k` of the cell with corners `p`
# in the planar metric of unit cross-section measure, up to its sign: one on a
# line, the edge's area vector on a quadrilateral, the bilinear face's on a
# hexahedron.
@inline _side_area(p::NTuple{2,SVector{1,T}}, k::Int, s::Int) where {T} = SVector(one(T))
@inline function _side_area(p::NTuple{4,SVector{2,T}}, k::Int, s::Int) where {T}
    a, b = k == 1 ? (1 + s, 3 + s) : (1 + 2s, 2 + 2s)
    return _rot(p[b] - p[a])
end
@inline function _side_area(p::NTuple{8,SVector{3,T}}, k::Int, s::Int) where {T}
    q = ntuple(Val(4)) do c
        # the corners of the side in the tensor order of the other two axes
        rest = k == 1 ? (2, 3) : k == 2 ? (1, 3) : (1, 2)
        bits = ((c - 1) & 1) << (rest[1] - 1) | (((c - 1) >> 1) & 1) << (rest[2] - 1)
        p[1+(bits|(s<<(k-1)))]
    end
    return sum(_face_sweeps(q))
end

"""
	cell_extents(p) -> SVector{D}

The extent of the cell with corners `p` along each coordinate direction `k`,
its mean chord `|Ω|/P_k`: `|Ω|` the cell's measure and `P_k = ½ Σ_f |S_f·e_k|`
its projected area normal to `e_k`, `S_f` its faces' area vectors, both in
the planar metric of unit cross-section measure whatever the coordinate
system, so the extent is a length. The node distance on a line, `Δx` and
`Δy` on a rectangle.
"""
@inline function cell_extents(p::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T}
    V = cell_volume_quadrature(p)
    P = zero(SVector{D,T})
    for k = 1:D, s = 0:1
        P += abs.(_side_area(p, k, s))
    end
    return V ./ (P ./ 2)
end

"""
	cell_corners(x, topology, i) -> NTuple

The corner positions of cell `i` in its node order, from the flat vector `x`
of the `D` coordinates of every node in turn.
"""
@inline cell_corners(x::AbstractVector, topo::MeshTopology{D}, i::Int) where {D} =
    map(nd -> SVector{D}(ntuple(k -> x[D*(nd-1)+k], Val(D))), topo.cells[i].nodes)

"""
	cell_velocity_gradient(g, topology::MeridianTopology, i, v) -> SMatrix{2,2}

The mean over the section of cell `i` of a meridian section, not weighted by the
radius, of the gradient in the section's own coordinates of the velocity with the node
values `v(n)`: the shape functions' gradient at the cell's centre, `∂v/∂ξ (∂x/∂ξ)⁻¹`,
which equals that mean on a straight-sided quadrilateral. Exact for a linear velocity.
Its trace is the rate of the section's area over the area, so with the hoop stretch
([`hoop_stretch`](@ref)) the strain rates add to the volume's. The section's area is
floored where the cell collapses, as its centre is guarded ([`geometry!`](@ref)).
"""
@inline function cell_velocity_gradient(
    g::MeshGeometry{2},
    topo::MeridianTopology,
    i::Int,
    v::F,
) where {F}
    n = topo.cells[i].nodes
    p = map(k -> g.node_position[k], n)
    w = map(v, n)
    # Twice the derivatives of the bilinear map at the cell's centre.
    x1, x2 = p[2] - p[1] + p[4] - p[3], p[3] - p[1] + p[4] - p[2]
    w1, w2 = w[2] - w[1] + w[4] - w[3], w[3] - w[1] + w[4] - w[2]
    # Four times the section's area, floored.
    φ = LENGTH_FLOOR_FRACTION * topo.reference_length^2
    a = smooth_floor(x1[1] * x2[2] - x1[2] * x2[1], 4φ)
    return (w1 * SVector(x2[2], -x2[1])' + w2 * SVector(-x1[2], x1[1])') / a
end

"""
	hoop_stretch(g, reference, i) -> Real

The stretch along the circumference of cell `i` of a meridian section whose mesh
moves with the solid: the radius of its centre over its radius in the `reference`
geometry. The determinant of the cell's deformation gradient times this stretch is
its volume over its reference volume.
"""
@inline hoop_stretch(g::MeshGeometry{2}, reference::MeshGeometry{2}, i::Int) =
    g.cell_center[i][1] / reference.cell_center[i][1]

"""
	cell_distance(g, topology, f)

Distance between the centers of the two cells of interior face `f`, measured
along the face normal (positive on a valid mesh).
"""
@inline function cell_distance(g::MeshGeometry, topo::MeshTopology, f::Int)
    o, nb = topo.faces[f].cells
    return sum((g.cell_center[nb] - g.cell_center[o]) .* g.face_normal[f])
end

"""
	center_to_face_distance(g, topology, f, i)

Distance from the center of cell `i` to face `f`, measured along the normal
pointing out of cell `i` (positive on a valid mesh).
"""
@inline function center_to_face_distance(
    g::MeshGeometry,
    topo::MeshTopology,
    f::Int,
    i::Int,
)
    d = sum((g.face_center[f] - g.cell_center[i]) .* g.face_normal[f])
    return topo.faces[f].cells[1] == i ? d : -d
end

"""
	reference_face_centers(mesh) -> Vector

The centre of every face at the mesh's reference positions: a number on a
line, an `SVector` on a mesh of more than one dimension.
"""
function reference_face_centers(mesh::Mesh{D}) where {D}
    topo = mesh.topology
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, mesh.positions), topo.cross_section, topo)
    return D == 1 ? [c[1] for c in g.face_center] : copy(g.face_center)
end
