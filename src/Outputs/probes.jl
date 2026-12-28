# ============================================================================
# Fields at points, along segments, on boundary faces and at level sets, read
# from the snapshots of a mesh of more than one dimension
# ============================================================================

# The snapshots of a mesh of more than one dimension, which these read.
function _snapshots(sol::PyrolysisSolution, name)
    store = sol.snapshots
    store === nothing && throw(
        ArgumentError(
            "$name reads the snapshots of a mesh of more than one dimension; on a " *
            "line read the fields with get_profile(sol, field, k) or sol(t)",
        ),
    )
    return store
end

# The cell values of `field` in the snapshot `snap`: a vector for `:T`, `:P`,
# `:φ` and for one component (`:ξj`, `:mj`, `:pj`), an `NC × n_cells` matrix
# for `:ξ`, `:m` and `:p`.
function _cell_values(snap, field::Symbol)
    field === :T && return snap.T
    field === :ξ && return snap.ξ
    field === :m && return snap.m
    field === :P && return snap.P
    field === :φ && return snap.φ
    field === :p && return snap.p
    s = string(field)
    for (prefix, f) in (("ξ", :ξ), ("xi", :ξ), ("m", :m), ("p", :p))
        startswith(s, prefix) || continue
        j = tryparse(Int, chopprefix(s, prefix))
        j === nothing && continue
        values = getproperty(snap, f)
        1 <= j <= size(values, 1) ||
            throw(ArgumentError("field :$field names component $j of $(size(values, 1))"))
        return values[j, :]
    end
    throw(
        ArgumentError("unknown field :$field; use :T, :ξ, :ξj, :m, :mj, :P, :φ, :p or :pj"),
    )
end

# The value of the cell values `φ` at the point of local coordinates `ξ` in
# cell `i` of the snapshot `snap`: the cell's value, plus with `interpolate`
# its least-squares gradient times the offset from its centre to the point's
# position at the snapshot (the local coordinates mapped through the
# snapshot's nodes), where the fit spans every direction.
function _value_at(topo, snap, φ::AbstractVector, i, ξ, interpolate)
    (interpolate && snap.active[i]) || return φ[i]
    G = _cell_gradient(topo, snap.cell_centers, snap.active, φ, i)
    G === nothing && return φ[i]
    p = map(nd -> snap.x[nd], topo.cells[i].nodes)
    return φ[i] + dot(G, _mapped(p, ξ) - snap.cell_centers[i])
end
_value_at(topo, snap, φ::AbstractMatrix, i, ξ, interpolate) =
    [_value_at(topo, snap, φ[j, :], i, ξ, interpolate) for j in axes(φ, 1)]

"""
	probe(sol, field, point; snapshot, interpolate = false)

The field `field` of snapshot `snapshot` ([`snapshot`](@ref)) at `point`, a
point of the reference mesh (its `D` coordinates [m]): `:T` (the
temperature [K]), `:ξ` (the concentrations [kg/m³], a vector) or `:ξj` for
component `j`, `:m` (the component masses [kg]) or `:mj`, `:P` (the pore
pressure [Pa]), `:φ` (the porosity), `:p` (the partial pressures [Pa], a
vector, zero for a condensed component) or `:pj`; the last four are `NaN`
where the material holds no gas. The point is
located once in the reference mesh, by its cell and its local coordinates in
that cell (Newton's method on the cell's multilinear map); a point in no cell
is refused. The value is that cell's; with `interpolate = true` it adds the
cell's least-squares gradient over its live face neighbours' centres times
the offset from the cell's centre to the point's position at the snapshot
(its local coordinates mapped through the snapshot's nodes), exact for a
linear field, and the cell's value where those centres do not span every
direction (a column one cell wide). On a meridian section the point is
`(r, z)`, a point of the section. A mesh of more than one dimension only; on
a line read [`get_profile`](@ref) or `sol(t)`.
"""
function probe(
    sol::PyrolysisSolution,
    field::Symbol,
    point;
    snapshot::Integer,
    interpolate::Bool = false,
)
    _snapshots(sol, "probe")
    topo = sol.definition.setup.topology
    _, i, ξ =
        _located_cell(topo, sol.definition.setup.reference.positions, point, "the point")
    snap = Outputs.snapshot(sol, snapshot)
    return _value_at(topo, snap, _cell_values(snap, field), i, ξ, interpolate)
end

"""
	line_profile(sol, field, a, b; n = 50, snapshot, interpolate = false)
	    -> (; distance, points, values)

The field `field` of snapshot `snapshot` at `n` points evenly spaced on the
segment from `a` to `b` of the reference mesh, ends included, each a
[`probe`](@ref) with the same `field` and `interpolate`: their `distance`
from `a` [m], the `points` and the `values` (a vector, or for `:ξ`, `:m` and
`:p` a matrix with one column per point). A point in no cell is refused.
"""
function line_profile(
    sol::PyrolysisSolution,
    field::Symbol,
    a,
    b;
    n::Integer = 50,
    snapshot::Integer,
    interpolate::Bool = false,
)
    _snapshots(sol, "line_profile")
    n >= 2 || throw(ArgumentError("line_profile needs n ≥ 2 points, got $n"))
    topo = sol.definition.setup.topology
    D = dimension(sol.definition.layout)
    x0 = sol.definition.setup.reference.positions
    pa, pb = _point(a, Val(D), "a"), _point(b, Val(D), "b")
    points = [pa + (m - 1) / (n - 1) * (pb - pa) for m = 1:n]
    snap = Outputs.snapshot(sol, snapshot)
    φ = _cell_values(snap, field)
    values = map(points) do p
        _, i, ξ = _located_cell(topo, x0, p, "the profile's point")
        _value_at(topo, snap, φ, i, ξ, interpolate)
    end
    return (;
        distance = [sqrt(sum(abs2, p - pa)) for p in points],
        points,
        values = φ isa AbstractMatrix ? reduce(hcat, values) : values,
    )
end

"""
	boundary_distribution(sol, tag; snapshot) -> (; t, faces, center, area, T, heat_flux, mass_flux)

Per live face of the boundary tag `tag` at snapshot `snapshot`, from one
residual evaluation of its state in a definition whose boundary states are
its own: the snapshot's time `t` [s], the faces, their `center` [m] and
`area` [m², for the mesh's cross-section measure on a mesh of two
dimensions: on a meridian section the face's surface of revolution within
the wedge, zero on the axis], the surface temperature `T` [K], the
`heat_flux` the condition applies, positive into the domain (under a
prescribed temperature the conducted flux) [W/m²], and the outward
`mass_flux` of every component summed [kg/(m²·s)]. Their area-weighted means
are the tag's series at that time (`sol.boundary_T`, `sol.boundary_heat_flux`,
`sol.boundary_mass_flux`); where the tag's faces have no area, as on the axis
of a meridian section, the series are their plain means. A mesh of more than
one dimension only.
"""
function boundary_distribution(sol::PyrolysisSolution, tag::Symbol; snapshot::Integer)
    store = _snapshots(sol, "boundary_distribution")
    def = _observer_definition(sol.definition)
    topo = def.setup.topology
    tag in boundary_tags(topo) || throw(
        ArgumentError(
            "tag :$tag is not a boundary tag of the mesh (its tags: " *
            join((":$x" for x in boundary_tags(topo)), ", ") *
            ")",
        ),
    )
    t = snapshot_times(store)[snapshot]
    u = _snapshot_state(store, snapshot)
    layout = def.layout
    ws = ResidualWorkspace(def, fill(T_REF, n_cells(layout)))
    residual!(zeros(state_length(layout)), u, def, t, ws)
    ds, c = buffers(ws, def, Float64)
    thermal = find_kernel(ThermalBoundaryKernel, def.kernels)
    bc = boundary_condition(thermal, tag)
    material = def.setup.material
    faces = _live_faces(topo, ds.active, tag)
    return (;
        t,
        faces,
        center = [ds.geometry.face_center[f] for f in faces],
        area = [ds.geometry.face_area[f] for f in faces],
        T = [c.T_face[f] for f in faces],
        heat_flux = [
            _face_heat_flux(thermal, bc, tag, f, c, ds, topo, material, t).net for
            f in faces
        ],
        mass_flux = [sum(_face_mass_fluxes(c, f, topo, ds.active)) for f in faces],
    )
end

"""
	contour(sol, field, level; snapshot) -> Vector{Vector{SVector{2,Float64}}}

The level set `field = level` of a scalar cell field (`:T`, `:ξj`, `:mj`,
`:P`, `:φ` or `:pj`, as [`probe`](@ref) reads them) at snapshot `snapshot` of a solution on a mesh
of two dimensions, as polylines of the snapshot's positions [m]. The field is
carried to each node as the mean, over the live cells around it, of the
cell's value plus its least-squares gradient times the offset to the node,
so the node values of a linear field are exact wherever those cells' fits
span every direction; each quadrilateral is cut on its edges by marching
squares, a saddle resolved by the cell's own value, and the segments are
joined where they share an edge. A polyline is closed when its first and
last points are the same. On a meridian section the polylines lie in the
section, in `(r, z)`.
"""
function contour(sol::PyrolysisSolution, field::Symbol, level::Real; snapshot::Integer)
    _snapshots(sol, "contour")
    topo = sol.definition.setup.topology
    topo isa MeshTopology{2} || throw(
        ArgumentError(
            "contour draws the level sets of a mesh of two dimensions; this mesh has " *
            "$(dimension(sol.definition.layout))",
        ),
    )
    snap = Outputs.snapshot(sol, snapshot)
    φ = _cell_values(snap, field)
    φ isa AbstractVector || throw(
        ArgumentError(
            "contour reads a scalar field (:T, :ξj, :mj, :P, :φ or :pj), not :$field",
        ),
    )
    nodal = _node_values(topo, snap, φ)
    return _contour(topo, snap.x, nodal, φ, snap.active, Float64(level))
end

# The node values of the cell values `φ`: per node the mean, over the live
# cells around it, of the cell's value plus its least-squares gradient times
# the offset to the node (the cell's value where its fit does not span every
# direction); `NaN` at a node of no live cell.
function _node_values(topo::MeshTopology, snap, φ::AbstractVector)
    sums = zeros(length(snap.x))
    counts = zeros(Int, length(snap.x))
    for i = 1:n_cells(topo)
        snap.active[i] || continue
        G = _cell_gradient(topo, snap.cell_centers, snap.active, φ, i)
        for nd in topo.cells[i].nodes
            sums[nd] +=
                G === nothing ? φ[i] : φ[i] + dot(G, snap.x[nd] - snap.cell_centers[i])
            counts[nd] += 1
        end
    end
    return [counts[nd] > 0 ? sums[nd] / counts[nd] : NaN for nd in eachindex(sums)]
end

# The level set `level` of the node values `nodal` on the live quadrilaterals
# of `topo` with node positions `x`, the cell values `φ` resolving saddles.
# The corners of a cell, in tensor order, are visited around the cell in the
# order (1, 2, 4, 3); a corner is above the level where its value is at least
# the level. A crossing on the edge from `a` to `b` lies where the values,
# linear along the edge, equal the level; it is keyed by the edge, or by the
# node where it falls on one, so the segments of neighbouring cells join.
function _contour(topo::MeshTopology{2}, x, nodal, φ, active, level)
    Key = Tuple{Int,Int}
    segments = Tuple{Key,SVector{2,Float64},Key,SVector{2,Float64}}[]
    function crossing(a, b)
        fa, fb = nodal[a], nodal[b]
        s = (level - fa) / (fb - fa)
        s == 0 && return (a, a), x[a]
        s == 1 && return (b, b), x[b]
        return (min(a, b), max(a, b)), x[a] + s * (x[b] - x[a])
    end
    for i = 1:n_cells(topo)
        active[i] || continue
        nodes = topo.cells[i].nodes
        ring = (nodes[1], nodes[2], nodes[4], nodes[3])
        any(nd -> isnan(nodal[nd]), ring) && continue
        above = map(nd -> nodal[nd] >= level, ring)
        # The edges around the cell whose ends lie on either side.
        cut = [e for e = 1:4 if above[e] != above[mod1(e + 1, 4)]]
        isempty(cut) && continue
        points = [crossing(ring[e], ring[mod1(e + 1, 4)]) for e in cut]
        if length(cut) == 2
            push!(segments, (points[1]..., points[2]...))
        else
            # A saddle: the corners on the side of the cell's own value are
            # joined through the cell; each corner on the other side is cut
            # off by the segment between its two edges. Corner `e` lies
            # between edges `e − 1` and `e`.
            centre_above = φ[i] >= level
            for e = 1:4
                above[e] == centre_above && continue
                before, after = findfirst(==(mod1(e - 1, 4)), cut), findfirst(==(e), cut)
                push!(segments, (points[before]..., points[after]...))
            end
        end
    end
    return _join(segments)
end

# The segments joined into polylines where they share an end key: open
# polylines from the keys that end one segment only, then closed ones.
function _join(segments)
    ends = Dict{Tuple{Int,Int},Vector{Tuple{Int,Int}}}()
    for (s, (k1, _, k2, _)) in enumerate(segments)
        push!(get!(ends, k1, Tuple{Int,Int}[]), (s, 1))
        push!(get!(ends, k2, Tuple{Int,Int}[]), (s, 2))
    end
    used = falses(length(segments))
    lines = Vector{SVector{2,Float64}}[]
    function walk(s, from)
        k, p =
            from == 1 ? (segments[s][1], segments[s][2]) : (segments[s][3], segments[s][4])
        line = [p]
        while true
            used[s] = true
            k, p =
                from == 1 ? (segments[s][3], segments[s][4]) :
                (segments[s][1], segments[s][2])
            push!(line, p)
            next = findfirst(((t, _),) -> !used[t], ends[k])
            next === nothing && break
            s, from = ends[k][next]
        end
        return line
    end
    starts = sort!([k for (k, v) in ends if length(v) == 1])
    for k in starts
        s, from = only(ends[k])
        used[s] || push!(lines, walk(s, from))
    end
    for s in eachindex(segments)
        used[s] || push!(lines, walk(s, 1))
    end
    return lines
end
