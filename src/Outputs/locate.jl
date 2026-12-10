# ============================================================================
# Points in a mesh: the cell that holds a point, and least-squares gradients
# ============================================================================

# A named point of the reference mesh: the cell that holds it and its local
# coordinates in that cell's reference cell [0, 1]^D.
struct ProbeLocation
    name::Symbol
    point::Vector{Float64}
    cell::Int
    coordinates::Vector{Float64}
end

# The point of local coordinates `ξ` of the multilinear cell with corners `p`
# (tensor order).
@inline function _mapped(p::NTuple{K,SVector{D,Float64}}, ξ::SVector{D,Float64}) where {K,D}
    N, _ = Meshes._shape(ξ)
    return sum(N[a] * p[a] for a = 1:K)
end

# The local coordinates of `point` in the multilinear cell with corners `p`, by
# Newton's method on the cell's map from the reference cell's centre: `nothing`
# where the iteration leaves the cell's map invertible or does not converge.
function _local_coordinates(
    p::NTuple{K,SVector{D,Float64}},
    point::SVector{D,Float64},
) where {K,D}
    ξ = SVector{D,Float64}(ntuple(_ -> 0.5, Val(D)))
    for _ = 1:50
        N, dN = Meshes._shape(ξ)
        x = sum(N[a] * p[a] for a = 1:K)
        J = sum(p[a] * dN[a, :]' for a = 1:K)
        d = det(J)
        (isfinite(d) && d > 0) || return nothing
        δ = J \ (x - point)
        ξ -= δ
        all(isfinite, ξ) || return nothing
        maximum(abs, δ) <= 1e-14 && return ξ
        maximum(abs, ξ) > 1e3 && return nothing
    end
    return nothing
end

# How far outside [0, 1] a local coordinate may fall and the point still be
# the cell's: a point on a face or an edge belongs to the first cell found.
const _INSIDE = 1e-10

# The cell of the mesh with topology `topo` and node coordinates `x` (flat, the
# `D` coordinates of every node in turn) that holds `point`, and the point's
# local coordinates there, or `nothing`.
function _locate(
    topo::MeshTopology{D},
    x::AbstractVector,
    point::SVector{D,Float64},
) where {D}
    for i = 1:n_cells(topo)
        p = cell_corners(x, topo, i)
        lo = reduce((a, b) -> min.(a, b), p)
        hi = reduce((a, b) -> max.(a, b), p)
        slack = _INSIDE * maximum(hi - lo)
        (any(point .< lo .- slack) || any(point .> hi .+ slack)) && continue
        ξ = _local_coordinates(p, point)
        ξ === nothing && continue
        all(c -> -_INSIDE <= c <= 1 + _INSIDE, ξ) || continue
        return i, clamp.(ξ, 0.0, 1.0)
    end
    return nothing
end

# A point given as `D` real coordinates.
function _point(point, ::Val{D}, what) where {D}
    length(point) == D || throw(
        ArgumentError("$what has $(length(point)) coordinates; the mesh has $D dimensions"),
    )
    return SVector{D,Float64}(ntuple(k -> Float64(point[k]), Val(D)))
end

# The cell of `point` in the mesh, refused where no cell holds it.
function _located_cell(topo::MeshTopology{D}, x::AbstractVector, point, what) where {D}
    q = _point(point, Val(D), what)
    found = _locate(topo, x, q)
    found === nothing &&
        throw(ArgumentError("$what at $(Tuple(q)) lies in no cell of the mesh"))
    return q, found...
end

# The named points of `probes` (`(name = point, …)`, each point the `D`
# coordinates of a point of the mesh) located in the mesh whose node
# coordinates are `x` (flat, the `D` coordinates of every node in turn): each
# point's cell and its local coordinates there. A point in no cell is refused.
function locate_probes(topo::MeshTopology, x::AbstractVector, probes)
    located = ProbeLocation[]
    for (name, point) in pairs(probes)
        q, cell, ξ = _located_cell(topo, x, point, "probe :$name")
        push!(located, ProbeLocation(Symbol(name), collect(q), cell, collect(ξ)))
    end
    return located
end

# The least-squares gradient of the cell values `φ` in live cell `i`, over its
# live face neighbours' centres `centers`, each weighted by the inverse square
# of its distance; `nothing` where those centres do not span every direction
# (the normal matrix's normalized determinant below `GRADIENT_SUPPORT`, as
# `gradient_support` counts the conduction's fits).
function _cell_gradient(
    topo::MeshTopology{D},
    centers::AbstractVector{<:SVector{D}},
    active::AbstractVector{Bool},
    φ::AbstractVector,
    i::Int,
) where {D}
    M = zero(SMatrix{D,D,Float64})
    b = zero(SVector{D,Float64})
    for f in topo.cells[i].faces
        o, nb = topo.faces[f].cells
        j = o == i ? nb : o
        (j == 0 || !active[j]) && continue
        d = centers[j] - centers[i]
        w = 1 / dot(d, d)
        M += w * d * d'
        b += w * (φ[j] - φ[i]) * d
    end
    t = tr(M)
    (t > 0 && det(M) / (t / D)^D >= Kernels.GRADIENT_SUPPORT) || return nothing
    return M \ b
end
