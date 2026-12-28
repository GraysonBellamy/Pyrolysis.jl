# ============================================================================
# Lines
# ============================================================================

"""
	line_mesh(x; coordinates = Planar(), cross_section = <default>,
	          bottom = :bottom, top = :top, fixed = false, lagrangian = Int[],
	          material_axis = nothing) -> Mesh{1}

A line with nodes at the strictly increasing positions `x` [m] (a coordinate in
planar geometry, a non-negative radius in cylindrical and spherical geometry),
the cells between them sized independently (to put nodes on the interfaces of a
layered material, for one).

Cell `i` lies between nodes `i` and `i + 1`; face `f` sits at node `f`. The
face at `x[1]` is tagged `bottom`, the face at `x[end]` is tagged `top`, and
every other face is `:interior` with its normal pointing toward increasing
`x`. `cross_section` is the planar face area, the axial length [m] of a
cylinder or the solid angle of a sphere (defaults 1, 1 and 4π); on a
cylindrical mesh of two dimensions it is the wedge angle [rad] instead
([`cell_mesh`](@ref)).

The back node `x[1]` is pinned. With `fixed = true` every node is pinned and
the geometry never changes. `lagrangian` lists the nodes that always move with
the solid. `material_axis` (1, 2 or 3) is the material axis the line runs
along: a component property given per axis (`PerAxis`) takes its
entry along it. A line that declares none takes no per-axis property.
"""
function line_mesh(
    x::AbstractVector{<:Real};
    coordinates::CoordinateSystem = Planar(),
    cross_section::Real = default_cross_section(coordinates),
    bottom::Symbol = :bottom,
    top::Symbol = :top,
    fixed::Bool = false,
    lagrangian::AbstractVector{<:Integer} = Int[],
    material_axis::Union{Nothing,Integer} = nothing,
)
    n_nodes = length(x)
    material_axis === nothing ||
        material_axis in 1:3 ||
        throw(ArgumentError("a material axis is 1, 2 or 3, got $material_axis"))
    n_nodes >= 2 || throw(ArgumentError("a line mesh needs at least two nodes"))
    all(isfinite, x) || throw(ArgumentError("node positions must be finite"))
    for n = 2:n_nodes
        x[n] > x[n-1] || throw(
            ArgumentError("node positions must increase strictly (x[$n] ≤ x[$(n-1)])"),
        )
    end
    if !(coordinates isa Planar) && x[1] < 0
        throw(ArgumentError("a radial mesh needs non-negative radii (x[1] = $(x[1]))"))
    end
    isfinite(cross_section) && cross_section > 0 ||
        throw(ArgumentError("cross_section must be finite and positive"))
    bottom === top && throw(ArgumentError("the two boundary tags must differ"))
    (bottom === :interior || top === :interior) &&
        throw(ArgumentError(":interior is not a boundary tag"))

    n_cells = n_nodes - 1
    faces = Vector{Face{1,1}}(undef, n_nodes)
    faces[1] = Face{1,1}((1,), (1, 0), bottom)
    for f = 2:n_cells
        faces[f] = Face{1,1}((f,), (f - 1, f), :interior)
    end
    faces[n_nodes] = Face{1,1}((n_nodes,), (n_cells, 0), top)
    cells = [Cell{1,2,2}((i, i + 1), (i, i + 1)) for i = 1:n_cells]

    tags = Dict{Symbol,Vector{Int}}(bottom => [1], top => [n_nodes])
    pinned = fixed ? collect(1:n_nodes) : [1]
    lag = sort!(unique(Int.(lagrangian)))
    all(n -> 1 <= n <= n_nodes, lag) ||
        throw(ArgumentError("lagrangian node ids must lie in 1:$n_nodes"))

    topology = MeshTopology{1,typeof(coordinates),Face{1,1},Cell{1,2,2}}(
        coordinates,
        faces,
        cells,
        n_nodes,
        tags,
        pinned,
        lag,
        Float64(cross_section),
        _shortest_step(x),
        material_axis === nothing ? nothing : Int(material_axis),
        nothing,
    )
    return Mesh(topology, [SVector{1,Float64}(xi) for xi in x])
end

# The smallest distance between successive nodes of a line: its reference length.
_shortest_step(x) = minimum(n -> Float64(x[n]) - Float64(x[n-1]), 2:length(x))

# ============================================================================
# The user constructors of a line
# ============================================================================

"""
	uniform_mesh(L, n_cells; options...) -> Mesh{1}

A line of `n_cells` equal cells from `0` to `L` [m]: node `i` at `(i − 1) L/n_cells`.
The face at `z = 0` is tagged `:bottom` and the face at `z = L` `:top`, unless
the keywords name them otherwise; cell 1 lies at `z = 0`. In cylindrical and spherical coordinates the
positions are radii, so the line runs from the axis or the centre to the
surface at radius `L`. The keywords are those of [`line_mesh`](@ref).

# Example
```julia
mesh = uniform_mesh(0.01, 100)   # 1 cm, 100 cells
```
"""
function uniform_mesh(L::Real, n_cells::Integer; options...)
    n_cells >= 1 || throw(ArgumentError("a mesh needs at least one cell"))
    Δz = Float64(L) / n_cells
    return line_mesh([(i - 1) * Δz for i = 1:(n_cells+1)]; options...)
end

"""
	stretched_mesh(L, n_cells, stretch; stretch_from = :top, options...) -> Mesh{1}

A line of `n_cells` cells from `0` to `L` [m] whose sizes grow geometrically by
the ratio `stretch ≥ 1` (1 is uniform) away from the end named by
`stretch_from`: `:top`, the end at `z = L` (the default), or `:bottom`, the end
at `z = 0`, where the finest cell then lies. The other keywords are those of
[`line_mesh`](@ref), whose `top` and `bottom` keywords tag those two ends.

# Example
```julia
# Fine cells at z = L, coarser toward z = 0
mesh = stretched_mesh(0.01, 50, 1.1)
```
"""
function stretched_mesh(
    L::Real,
    n_cells::Integer,
    stretch::Real;
    stretch_from::Symbol = :top,
    options...,
)
    n_cells >= 1 || throw(ArgumentError("a mesh needs at least one cell"))
    stretch_from in (:top, :bottom) || throw(
        ArgumentError("stretch_from must be :top or :bottom, got $(repr(stretch_from))"),
    )
    L = Float64(L)
    stretch = Float64(stretch)
    stretch >= 1.0 - 1e-10 || throw(
        ArgumentError(
            "stretch must be ≥ 1 (got $stretch); use stretch_from to choose " *
            "which boundary gets the finest cells",
        ),
    )
    n_nodes = n_cells + 1
    if abs(stretch - 1.0) < 1e-10
        z = collect(range(0.0, L, length = n_nodes))
    else
        # Built from the finest cell at z = 0: Δz_i = Δz_0 stretch^i, summing
        # to L, then scaled to end at L exactly.
        Δz_0 = L * (stretch - 1.0) / (stretch^n_cells - 1.0)
        z = zeros(n_nodes)
        for i = 2:n_nodes
            z[i] = z[i-1] + Δz_0 * stretch^(i - 2)
        end
        z .*= L / z[end]
    end
    stretch_from === :top && (z = L .- reverse(z))
    # The scaling and the reflection can leave the ends an ulp off.
    z[1] = 0.0
    z[end] = L
    return line_mesh(z; options...)
end

# ============================================================================
# Quadrilaterals and hexahedra
# ============================================================================

# The local corners of side `s ∈ (0, 1)` of axis `k` of the reference cell, in
# the tensor order of the remaining axes, transposed where needed so that the
# side's area vector `∫ ∂x/∂s × ∂x/∂t` points out of the cell. The tensor
# order's area vector points along `(−1)^(k−1) e_k`; the outward normal is
# `(2s − 1) e_k`.
function _side_corners(D::Int, k::Int, s::Int)
    corners = [a for a = 1:(1<<D) if ((a - 1) >> (k - 1)) & 1 == s]
    if (2s - 1) != (isodd(k) ? 1 : -1)
        if D == 2
            reverse!(corners)
        else
            corners[2], corners[3] = corners[3], corners[2]
        end
    end
    return corners
end

"""
	cell_mesh(positions, cells; tag, coordinates = Planar(), cross_section,
	          pinned = nothing, fixed = false, lagrangian = Int[],
	          columns = nothing) -> Mesh{D}

A mesh of quadrilaterals (`D = 2`) or hexahedra (`D = 3`) from the
node positions (`SVector{D}` each) and, per cell, its `2^D` node ids in the
tensor order of the reference cell `[0, 1]^D`, the first axis fastest (on a
quadrilateral `(0, 0), (1, 0), (0, 1), (1, 1)`). Every cell must be valid: the Jacobian
determinant of its multilinear map positive at each of its corners
([`corner_jacobians`](@ref)), which on a quadrilateral makes it positive
throughout the cell.

Faces are the cells' sides, matched by their node sets. A side two cells
share is one interior face owned by the lower-numbered cell, its normal
pointing from the owner to the neighbour; a side no other cell shares is a
boundary face, its normal outward, tagged `tag(i, k, s)` for side
`s ∈ (0, 1)` of axis `k` of cell `i`. A face's nodes are in the tensor order
of its side's remaining axes, transposed where needed so that its area
vector points along its normal.

The nodes of the faces tagged with a tag in `pinned` are pinned; `pinned =
nothing` pins the faces tagged `:bottom` where the mesh has that tag and no
node otherwise (whether a moving mesh without a pinned node is determined is
its closure's to decide). With `fixed = true` every node is pinned.
`lagrangian` lists the nodes that always move with the solid.

`columns` declares the lines of nodes the solid moves along, which the column
closure needs (`solve`'s `closure = :column`, which a moving mesh of quadrilaterals
that declares them takes where its solve names no closure): the coordinate axis `k`
they all run along, or one direction per node (a nonzero vector, normalised here), or
`nothing` for a mesh that has none. They must be straight columns, or the mesh is refused: at
the node positions every side of a cell that lies between two columns runs along
them, at each of its nodes, and only the two sides the columns cross do not.

`coordinates` is the mesh's coordinate system ([`CoordinateSystem`](@ref)) and
`cross_section` its measure. A planar mesh of quadrilaterals has the positions
`(x, y)` and the depth [m] as its measure, its face areas and cell volumes its
edges' lengths and its cells' areas times the depth (1 m by default); a mesh
of hexahedra is planar, holds its own areas and volumes, and refuses a
measure other than 1. A `Cylindrical` mesh of quadrilaterals is the meridian
section of a body of revolution: positions `(r, z)` with `r ≥ 0` (a node at
negative radius is refused by name), the measure its wedge angle [rad] in
`(0, 2π]` (the full turn by default). There a boundary face whose nodes all
lie at `r = 0` is tagged `:axis` without calling `tag`, and `tag` may not
return `:axis` for another face; on every other mesh `:axis` is an ordinary
tag. Spherical coordinates are a line's.
"""
function cell_mesh(
    positions::AbstractVector{<:SVector{D,<:Real}},
    cells::AbstractVector{<:NTuple{K,Integer}};
    tag,
    coordinates::CoordinateSystem = Planar(),
    cross_section::Union{Nothing,Real} = nothing,
    pinned = nothing,
    fixed::Bool = false,
    lagrangian::AbstractVector{<:Integer} = Int[],
    columns = nothing,
) where {D,K}
    D in (2, 3) || throw(ArgumentError("cell meshes are two- or three-dimensional"))
    K == 1 << D || throw(ArgumentError("a $(D)D cell has $(1 << D) nodes, not $K"))
    coordinates isa Spherical && throw(ArgumentError("spherical coordinates are a line's"))
    D == 3 &&
        !(coordinates isa Planar) &&
        throw(
            ArgumentError(
                "a mesh of hexahedra is planar: cylindrical coordinates are a meridian " *
                "section's, a mesh of quadrilaterals",
            ),
        )
    cross_section = something(cross_section, default_cross_section(coordinates, Val(D)))
    isfinite(cross_section) && cross_section > 0 ||
        throw(ArgumentError("cross_section must be finite and positive"))
    D == 3 &&
        cross_section != 1 &&
        throw(
            ArgumentError(
                "a mesh of hexahedra holds its own areas and volumes: its cross_section is 1",
            ),
        )
    coordinates isa Cylindrical &&
        cross_section > 2π &&
        throw(
            ArgumentError(
                "the cross_section of a meridian section is its wedge angle, in (0, 2π]",
            ),
        )
    nn = length(positions)
    all(p -> all(isfinite, p), positions) ||
        throw(ArgumentError("node positions must be finite"))
    isempty(cells) && throw(ArgumentError("a cell mesh needs at least one cell"))
    for (i, c) in enumerate(cells)
        all(n -> 1 <= n <= nn, c) ||
            throw(ArgumentError("cell $i names a node outside 1:$nn"))
        allunique(c) || throw(ArgumentError("cell $i repeats a node"))
        p = ntuple(a -> SVector{D,Float64}(positions[c[a]]), K)
        a = invalid_corner(p)
        a == 0 || throw(
            ArgumentError(
                "cell $i is not valid: the Jacobian of its map is not positive at its " *
                "corner node $(c[a])",
            ),
        )
    end
    rz = coordinates isa Cylindrical
    if rz
        for (n, p) in enumerate(positions)
            p[1] < 0 && throw(
                ArgumentError(
                    "node $n lies at the negative radius $(p[1]): a meridian section " *
                    "lies in r ≥ 0",
                ),
            )
        end
    end

    KF = K ÷ 2
    sides = [_side_corners(D, k, s) for k = 1:D for s = 0:1]
    FT = Face{D,KF}
    faces = FT[]
    owner_side = Tuple{Int,Int,Int}[]
    lookup = Dict{NTuple{KF,Int},Int}()
    cell_faces = Vector{NTuple{2D,Int}}(undef, length(cells))
    for (i, c) in enumerate(cells)
        ids = ntuple(2D) do e
            k, s = (e - 1) ÷ 2 + 1, (e - 1) % 2
            nodes = ntuple(q -> Int(c[sides[e][q]]), KF)
            key = Tuple(sort!(collect(nodes)))
            f = get(lookup, key, 0)
            if f == 0
                push!(faces, FT(nodes, (i, 0), :interior))
                push!(owner_side, (i, k, s))
                f = lookup[key] = length(faces)
            else
                o, nb = faces[f].cells
                nb == 0 ||
                    throw(ArgumentError("a face is shared by more than two cells"))
                faces[f] = FT(faces[f].nodes, (o, i), :interior)
            end
            f
        end
        cell_faces[i] = ids
    end

    tags = Dict{Symbol,Vector{Int}}()
    for f in eachindex(faces)
        faces[f].cells[2] == 0 || continue
        on_axis = rz && all(n -> positions[n][1] == 0, faces[f].nodes)
        t = on_axis ? :axis : tag(owner_side[f]...)
        !on_axis &&
            rz &&
            t === :axis &&
            throw(
                ArgumentError(
                    "the tag :axis is the axis's on a meridian section: face $f, off " *
                    "r = 0, takes another tag",
                ),
            )
        t isa Symbol && t !== :interior ||
            throw(ArgumentError("boundary tags must be symbols other than :interior"))
        faces[f] = FT(faces[f].nodes, faces[f].cells, t)
        push!(get!(tags, t, Int[]), f)
    end
    pinned = something(pinned, haskey(tags, :bottom) ? (:bottom,) : ())
    for t in pinned
        haskey(tags, t) || throw(ArgumentError("cannot pin :$t, which tags no face"))
    end
    pin =
        fixed ? collect(1:nn) :
        sort!(unique([n for t in pinned for f in tags[t] for n in faces[f].nodes]))
    lag = sort!(unique(Int.(lagrangian)))
    all(n -> 1 <= n <= nn, lag) ||
        throw(ArgumentError("lagrangian node ids must lie in 1:$nn"))
    columns = _column_declaration(columns, Val(D), nn)
    bent = _bent_cell(columns, positions, cells)
    bent == 0 || throw(ArgumentError(_bent_columns(bent)))

    CT = Cell{D,2D,K}
    topology = MeshTopology{D,typeof(coordinates),FT,CT}(
        coordinates,
        faces,
        [CT(cell_faces[i], ntuple(a -> Int(cells[i][a]), K)) for i in eachindex(cells)],
        nn,
        tags,
        pin,
        lag,
        Float64(cross_section),
        _shortest_face(positions, faces),
        nothing,
        columns,
    )
    return Mesh(topology, [SVector{D,Float64}(p) for p in positions])
end

# The columns of a mesh of `nn` nodes as its topology holds them: none, a
# coordinate axis, or one unit vector per node.
_column_declaration(::Nothing, ::Val, nn) = nothing
function _column_declaration(axis::Integer, ::Val{D}, nn) where {D}
    1 <= axis <= D || throw(ArgumentError("the columns run along an axis in 1:$D"))
    return Int(axis)
end
function _column_declaration(directions::AbstractVector, ::Val{D}, nn) where {D}
    length(directions) == nn ||
        throw(ArgumentError("the columns need one direction per node, $nn of them"))
    return map(enumerate(directions)) do (n, d)
        v = SVector{D,Float64}(d)
        ℓ = norm(v)
        isfinite(ℓ) && ℓ > 0 ||
            throw(ArgumentError("the column's direction at node $n is zero or not finite"))
        v / ℓ
    end
end

# The reference length of a mesh of quadrilaterals or hexahedra at the node
# positions it is built with: its shortest side, or the square root of its
# smallest face area.
function _shortest_face(positions::AbstractVector{<:SVector{D}}, faces) where {D}
    h = Inf
    for face in faces
        h = min(h, _face_size(map(n -> SVector{D,Float64}(positions[n]), face.nodes)))
    end
    return h
end
_face_size(p::NTuple{2,SVector{2,Float64}}) = norm(p[2] - p[1])
_face_size(p::NTuple{4,SVector{3,Float64}}) = sqrt(norm(sum(_face_sweeps(p))))

# The boundary tags of a box mesh, per axis and side: x, then y, then z, the
# last axis running from `:bottom` to `:top`.
_box_tags(::Val{2}) = ((:left, :right), (:bottom, :top))
_box_tags(::Val{3}) = ((:left, :right), (:front, :back), (:bottom, :top))

"""
	box_mesh(node_coordinates...; transform = identity, coordinates = Planar(),
	         cross_section, pinned = nothing, fixed = false,
	         lagrangian = Int[], columns = nothing) -> Mesh{D}

A structured mesh of quadrilaterals (two vectors of node coordinates) or
hexahedra (three) on the tensor product of the strictly increasing node
coordinates of each axis, every node then moved by
`transform(x::SVector) -> SVector`. Nodes and cells are numbered with the
first axis fastest. The sides are tagged `:left` and `:right` along x, then
`:bottom` and `:top` along the last axis, and on hexahedra `:front` and `:back`
along y. With `coordinates = Cylindrical()` the axes are `r` and `z`: the box is a
solid cylinder where `r[1] = 0`, its faces on the axis tagged `:axis` in place
of `:left`, and a hollow one where `r[1] > 0`.

The box's lines of nodes along its last axis are the columns the solid moves along
([`cell_mesh`](@ref)), or those along its axis `k` with `columns = k` (`1` for a
cylinder whose solid moves along its radius). Without a `transform` they run along
that coordinate axis; with one, a node's direction is that of the chord between its
neighbours on its line (between the node and its neighbour at a line's ends), or the
coordinate axis every chord runs along. A `transform` that bends the lines leaves
the box without columns, and refuses a `columns = k` that asks for them.
`pinned = nothing` pins the side the columns start from, `:bottom` for the last axis
and for a box without columns; no node where that side is the axis `r = 0`. Other
keywords as [`cell_mesh`](@ref).
"""
function box_mesh(
    node_coordinates::Vararg{AbstractVector{<:Real},D};
    transform = identity,
    coordinates::CoordinateSystem = Planar(),
    cross_section::Union{Nothing,Real} = nothing,
    pinned = nothing,
    fixed::Bool = false,
    lagrangian::AbstractVector{<:Integer} = Int[],
    columns::Union{Nothing,Integer} = nothing,
) where {D}
    D in (2, 3) || throw(ArgumentError("box meshes are two- or three-dimensional"))
    columns === nothing ||
        1 <= columns <= D ||
        throw(ArgumentError("the columns run along an axis in 1:$D"))
    for (k, x) in enumerate(node_coordinates)
        length(x) >= 2 || throw(ArgumentError("axis $k needs at least two nodes"))
        all(n -> x[n] > x[n-1], 2:length(x)) ||
            throw(ArgumentError("the node coordinates of axis $k must increase strictly"))
    end
    dims = ntuple(k -> length(node_coordinates[k]), Val(D))
    ids = LinearIndices(dims)
    positions = [
        SVector{D,Float64}(
            transform(SVector{D,Float64}(ntuple(k -> node_coordinates[k][I[k]], Val(D)))),
        ) for I in CartesianIndices(dims)
    ][:]
    cells = [
        ntuple(
            a -> ids[CartesianIndex(ntuple(k -> I[k] + ((a - 1) >> (k - 1)) & 1, Val(D)))],
            1 << D,
        ) for I in CartesianIndices(dims .- 1)
    ][:]
    names = _box_tags(Val(D))
    if pinned === nothing
        base = something(columns, D)
        on_axis =
            base == 1 &&
            D == 2 &&
            coordinates isa Cylindrical &&
            all(I -> positions[ids[I]][1] == 0, CartesianIndices((1, dims[2])))
        pinned = on_axis ? () : (names[base][1],)
    end
    return cell_mesh(
        positions,
        cells;
        tag = (i, k, s) -> names[k][s+1],
        coordinates,
        cross_section,
        pinned,
        fixed,
        lagrangian,
        columns = _box_columns(positions, cells, dims, columns, transform),
    )
end

# The columns of a box of `dims` nodes: its lines along the axis `asked` for, by
# default the last, or none where nothing is asked and a `transform` bends them.
function _box_columns(positions, cells, dims::NTuple{D,Int}, asked, transform) where {D}
    k = Int(something(asked, D))
    transform === identity && return k
    directions = _line_directions(positions, dims, k)
    _bent_cell(directions, positions, cells) == 0 && return directions
    asked === nothing && return nothing
    throw(ArgumentError("the mesh's lines of nodes along axis $k are not straight columns"))
end

# The direction at every node of a box of `dims` nodes of its line of nodes along
# the box's axis `k`: the chord between its neighbours on the line, one-sided at
# the line's ends. The coordinate axis every chord runs along, where there is one.
function _line_directions(positions::Vector{SVector{D,Float64}}, dims, k::Int) where {D}
    ids = LinearIndices(dims)
    chords = map(vec(collect(CartesianIndices(dims)))) do I
        at(i) = positions[ids[CartesianIndex(Base.setindex(Tuple(I), i, k))]]
        at(min(I[k] + 1, dims[k])) - at(max(I[k] - 1, 1))
    end
    for a = 1:D
        all(c -> c[a] != 0 && all(m -> m == a || c[m] == 0, 1:D), chords) && return a
    end
    return chords
end

# ============================================================================
# Polar meshes
# ============================================================================

function _check_radii(r::AbstractVector{<:Real})
    length(r) >= 2 || throw(ArgumentError("a polar mesh needs at least two radii"))
    r[1] > 0 || throw(
        ArgumentError(
            "a polar mesh needs a positive inner radius: a solid disc is not a mesh of " *
            "quadrilaterals about its centre",
        ),
    )
    all(n -> r[n] > r[n-1], 2:length(r)) ||
        throw(ArgumentError("the radii of a polar mesh must increase strictly"))
    return nothing
end

"""
	annulus_mesh(r, n_θ; cross_section, pinned = nothing, fixed = false,
	             lagrangian = Int[]) -> Mesh{2}

A full annulus of quadrilaterals in planar coordinates: the nodes at
`(r_i cos θ_j, r_i sin θ_j)` on the strictly increasing radii `r` [m] and the
`n_θ ≥ 3` angles `θ_j = 2π(j − 1)/n_θ`, joined by straight edges. Nodes and
cells are numbered with the radial index fastest; a cell's reference axes are
radial and counter-clockwise. The last ring of cells closes on the first ring's
nodes, so the mesh has no boundary along `θ`: its boundary faces are the inner
circle's, tagged `:inner`, and the outer circle's, tagged `:outer`. The mesh
declares no columns: around a closed ring there are as many rays as cells, so
with one circle held the cells' volume balances are dependent where `n_θ` is
even, and where it is odd they fix every ray's motion and leave the closure none
to choose. The chords
make the mesh's area `(n_θ/2) sin(2π/n_θ) (r_o² − r_i²)`, which falls short of
the annulus's by a relative `O(n_θ⁻²)`.

The inner radius must be positive: a solid disc is not a mesh of
quadrilaterals about its centre, and is run as an annulus with a small
insulated hole. No node is pinned unless `pinned` names a tag. The measure is
the depth [m] (1 by default); keywords as [`cell_mesh`](@ref).
"""
function annulus_mesh(
    r::AbstractVector{<:Real},
    n_θ::Integer;
    cross_section::Union{Nothing,Real} = nothing,
    pinned = nothing,
    fixed::Bool = false,
    lagrangian::AbstractVector{<:Integer} = Int[],
)
    _check_radii(r)
    n_θ >= 3 || throw(ArgumentError("an annulus needs at least three cells around"))
    nr = length(r)
    positions = [
        Float64(r[i]) * SVector(reverse(sincospi(2 * (j - 1) / n_θ))) for j = 1:n_θ for
        i = 1:nr
    ]
    id(i, j) = i + (mod1(j, n_θ) - 1) * nr
    cells = [
        (id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1)) for j = 1:n_θ for
        i = 1:(nr-1)
    ]
    # Every side along θ is shared by two cells: only the circles are tagged.
    return cell_mesh(
        positions,
        cells;
        tag = (i, k, s) -> s == 0 ? :inner : :outer,
        cross_section,
        pinned,
        fixed,
        lagrangian,
    )
end

"""
	sector_mesh(r, θ; cross_section, pinned = nothing, fixed = false,
	            lagrangian = Int[]) -> Mesh{2}

A sector of an annulus of quadrilaterals in planar coordinates: the nodes at
`(r_i cos θ_j, r_i sin θ_j)` on the strictly increasing radii `r` [m] and the
strictly increasing node angles `θ` [rad], joined by straight edges. Nodes and
cells are numbered with the radial index fastest; a cell's reference axes are
radial and counter-clockwise; the rays are the mesh's columns, but where a cell
spans a half turn, which leaves the mesh without columns. The boundary faces are
tagged `:inner` and `:outer` on the circles, `:start` on the ray at `θ[1]` and
`:stop` on the ray at `θ[end]`.

The inner radius must be positive and the sector must span less than a full
turn (a full ring is an [`annulus_mesh`](@ref)); a cell spanning more than π is
refused as not valid. No node is pinned unless `pinned` names a tag. The
measure is the depth [m] (1 by default); keywords as [`cell_mesh`](@ref).
"""
function sector_mesh(
    r::AbstractVector{<:Real},
    θ::AbstractVector{<:Real};
    cross_section::Union{Nothing,Real} = nothing,
    pinned = nothing,
    fixed::Bool = false,
    lagrangian::AbstractVector{<:Integer} = Int[],
)
    _check_radii(r)
    length(θ) >= 2 || throw(ArgumentError("a sector needs at least two node angles"))
    all(n -> θ[n] > θ[n-1], 2:length(θ)) ||
        throw(ArgumentError("the node angles of a sector must increase strictly"))
    θ[end] - θ[1] < 2π || throw(
        ArgumentError(
            "a sector spans less than a full turn: a full ring is an annulus_mesh",
        ),
    )
    nr = length(r)
    positions = [
        Float64(r[i]) * SVector(reverse(sincos(Float64(θ[j])))) for j = 1:length(θ) for
        i = 1:nr
    ]
    id(i, j) = i + (j - 1) * nr
    cells = [
        (id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1)) for j =
            1:(length(θ)-1) for i = 1:(nr-1)
    ]
    names = ((:inner, :outer), (:start, :stop))
    # The rays are the columns, but where a cell spans a half turn: its sides on the
    # circles then run along them too.
    columns = _bent_cell(positions, positions, cells) == 0 ? positions : nothing
    return cell_mesh(
        positions,
        cells;
        tag = (i, k, s) -> names[k][s+1],
        cross_section,
        pinned,
        fixed,
        lagrangian,
        columns,
    )
end
