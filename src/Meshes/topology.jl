# ============================================================================
# Coordinate systems
# ============================================================================

"""
	CoordinateSystem

How the face areas and cell volumes of a mesh follow from its node positions.
In 1D the position is the coordinate `x` along the column (planar) or the
radius `r` (cylindrical, spherical). The mesh's cross-section measure `A`
completes the metric: the face area in planar geometry, the axial length of
a cylinder, the solid angle of a sphere. On a mesh of quadrilaterals the
coordinates are `(x, y)` in planar geometry, the measure the mesh's depth
[m], and `(r, z)` in cylindrical geometry, the meridian section of a body of
revolution about `r = 0`, the measure the wedge angle [rad]. Spherical
coordinates are a line's.
"""
abstract type CoordinateSystem end

"""
	Planar

Planar coordinates. On a line the face area is the measure `A` and the cell volume
`A (x₊ − x₋)`; on a mesh of quadrilaterals the measure is the depth [m], which
multiplies the edges' lengths and the cells' areas; hexahedra hold their own areas
and volumes, and their measure is 1.
"""
struct Planar <: CoordinateSystem end

"""
	Cylindrical

Cylindrical coordinates. On a line the position is the radius: face area
`2π r A`, cell volume `π (r₊² − r₋²) A`, the measure `A` the axial length
[m]. On a mesh of quadrilaterals the node positions are `(r, z)`, the
meridian section revolved about the axis `r = 0` over the wedge angle `Θ`
[rad], the mesh's measure: a face of the section of length `L` between radii
`r₁` and `r₂` has area `Θ L (r₁ + r₂)/2`, a cell the volume `Θ ∫ r dA` of its
section.
"""
struct Cylindrical <: CoordinateSystem end

"Spherical radial coordinates: face area `A r²`, cell volume `A (r₊³ − r₋³) / 3`."
struct Spherical <: CoordinateSystem end

"""
	geometric_dimension(coordinates) -> Int

The exponent `d` of the coordinate system on a line: face areas scale as
`r^(d − 1)` and every cell satisfies `V = (1/d) Σ_f A_f (x_f · n_f)`.
"""
geometric_dimension(::Planar) = 1
geometric_dimension(::Cylindrical) = 2
geometric_dimension(::Spherical) = 3

"""
	face_area(coordinates, r, A)

Area of the face at position `r` for the cross-section measure `A`.
"""
@inline face_area(::Planar, r, A) = A + zero(r)
@inline face_area(::Cylindrical, r, A) = 2π * r * A
@inline face_area(::Spherical, r, A) = A * r^2

"""
	shell_volume(coordinates, r₋, r₊, A)

Volume between the faces at `r₋` and `r₊` for the cross-section measure `A`.
Negative when the faces are inverted; the state mapping floors it.
"""
@inline shell_volume(::Planar, r0, r1, A) = A * (r1 - r0)
@inline shell_volume(::Cylindrical, r0, r1, A) = π * (r1^2 - r0^2) * A
@inline shell_volume(::Spherical, r0, r1, A) = A * (r1^3 - r0^3) / 3

"""
	outer_position(coordinates, r₋, V, A)

The position `r₊` of the face that encloses the volume `V` above the face at
`r₋` for the cross-section measure `A`: the inverse of
[`shell_volume`](@ref) in its upper face.
"""
@inline outer_position(::Planar, r0, V, A) = r0 + V / A
@inline outer_position(::Cylindrical, r0, V, A) = sqrt(r0^2 + V / (π * A))
@inline outer_position(::Spherical, r0, V, A) = cbrt(r0^3 + 3V / A)

# The cross-section measure a line gets when the caller names none: unit area,
# unit axial length, the full sphere.
default_cross_section(::Planar) = 1.0
default_cross_section(::Cylindrical) = 1.0
default_cross_section(::Spherical) = 4π

# The cross-section measure of a mesh of two or three dimensions when the
# caller names none: a depth of 1 m for planar quadrilaterals, the full turn
# for a meridian section; hexahedra hold their own areas and volumes, and
# their measure is 1.
default_cross_section(::Planar, ::Val{D}) where {D} = 1.0
default_cross_section(::Cylindrical, ::Val{2}) = 2π

# ============================================================================
# Faces, cells, topology
# ============================================================================

"""
	Face{D,K}

A face of a `D`-dimensional mesh with `K` nodes (one in 1D).

`cells = (owner, neighbour)`; the neighbour is `0` on a boundary face. The
face normal points from the owner to the neighbour, so on a boundary face it
points out of the domain. `tag` is the face's boundary tag, by which the
boundary conditions are keyed, on a boundary face, and `:interior` or the
name of an interface between regions on an interior face.
"""
struct Face{D,K}
    nodes::NTuple{K,Int}
    cells::Tuple{Int,Int}
    tag::Symbol
end

"""
	Cell{D,F,K}

A cell of a `D`-dimensional mesh with `F` faces and `K` nodes (two of each in 1D).
"""
struct Cell{D,F,K}
    faces::NTuple{F,Int}
    nodes::NTuple{K,Int}
end

"""
	MeshTopology{D,C,FT,CT}

Immutable connectivity of a mesh: faces, cells, the node count, the boundary
tags (tag → face ids), the coordinate system, the cross-section measure
`A₀` and the reference length.

`pinned` lists the nodes whose velocity is zero; a mesh with every node pinned
is fixed. `lagrangian` lists the nodes that always move with the solid (layer
interfaces); with the mesh velocity equal to the solid velocity every node does.
`reference_length` [m] is the shortest edge of the mesh at the positions it was
built with: the smallest distance between successive nodes of a line, the
shortest side of a mesh of quadrilaterals, the square root of the smallest face
area of a mesh of hexahedra. It sizes the floors that keep the metric of a
collapsed face or cell finite (`LENGTH_FLOOR_FRACTION`). `material_axis` is the
material axis a line runs along (1, 2 or 3; see `PerAxis`), or `nothing`.

`columns` states the lines of nodes the solid moves along on a mesh of two or
three dimensions, by their direction at every node: the coordinate axis `k`
where every column runs along it, one unit vector per node otherwise, and
`nothing` on a mesh that declares none (a line's nodes are one column, which
needs no declaration).
"""
struct MeshTopology{D,C<:CoordinateSystem,FT<:Face{D},CT<:Cell{D}}
    coordinates::C
    faces::Vector{FT}
    cells::Vector{CT}
    n_nodes::Int
    boundary_tags::Dict{Symbol,Vector{Int}}
    pinned::Vector{Int}
    lagrangian::Vector{Int}
    cross_section::Float64
    reference_length::Float64
    material_axis::Union{Nothing,Int}
    columns::Union{Nothing,Int,Vector{SVector{D,Float64}}}
end

"""
	MeridianTopology

The topology of a meridian section: quadrilaterals in the coordinates `(r, z)` of a
body of revolution.
"""
const MeridianTopology = MeshTopology{2,Cylindrical}

@inline n_cells(t::MeshTopology) = length(t.cells)
@inline n_faces(t::MeshTopology) = length(t.faces)
@inline n_nodes(t::MeshTopology) = t.n_nodes

"""
	boundary_tags(topology) -> Vector{Symbol}

The boundary tags of the mesh, sorted.
"""
boundary_tags(t::MeshTopology) = sort!(collect(keys(t.boundary_tags)))

"""
	boundary_faces(topology, tag) -> Vector{Int}

The face ids carrying boundary tag `tag`.
"""
function boundary_faces(t::MeshTopology, tag::Symbol)
    haskey(t.boundary_tags, tag) ||
        throw(ArgumentError("mesh has no boundary tagged :$tag (has $(boundary_tags(t)))"))
    return t.boundary_tags[tag]
end

"""
	interior_faces(topology, tag) -> Vector{Int}

The interior faces (between two cells) carrying the tag `tag`, in order; an
interface between regions tags its faces with its name.
"""
interior_faces(t::MeshTopology, tag::Symbol) =
    [f for f in eachindex(t.faces) if t.faces[f].cells[2] != 0 && t.faces[f].tag === tag]

"""
	interior_tags(topology) -> Vector{Symbol}

The tags of interior faces other than `:interior`, sorted.
"""
interior_tags(t::MeshTopology) =
    sort!(unique!([f.tag for f in t.faces if f.cells[2] != 0 && f.tag !== :interior]))

"""
	axis_faces(topology) -> Vector{Int}

The boundary faces that lie on the mesh's axis of revolution, whose areas are
zero: the faces tagged `:axis` of a meridian section (a cylindrical mesh of
quadrilaterals), none on a mesh with no revolved direction, where `:axis` is
an ordinary tag.
"""
axis_faces(::MeshTopology) = Int[]
axis_faces(t::MeshTopology{2,Cylindrical}) = get(t.boundary_tags, :axis, Int[])

"""
	geometric_dimension(topology) -> Int

The dimension of the body the mesh describes: the mesh's own dimension plus
its revolved directions. A line's is its coordinate system's,
`geometric_dimension(topology.coordinates)`; a planar mesh's is its
dimension, and a meridian section's three. Every cell satisfies
`V = (1/d) Σ_f A_f (x_f · n_f)` with `d` this dimension.
"""
geometric_dimension(t::MeshTopology{D}) where {D} =
    D + geometric_dimension(t.coordinates) - 1

"""
	is_fixed(topology) -> Bool

Whether every node is pinned, so the geometry never changes.
"""
is_fixed(t::MeshTopology) = length(t.pinned) == t.n_nodes

"""
	live_face(topology, active, f) -> Int

The face that bounds the live cells on the side of boundary face `f`: `f`
while its owner is live; otherwise, across a block of dead cells each the
neighbour of the next face inward, the first face whose owner is live. Zero
when no live cell remains on that side, or when the dead block is not ordered
owner inward of neighbour (the faces' normals would then point into the live
cells). `active` flags the live cells.
"""
@inline function live_face(topo::MeshTopology{1}, active::AbstractVector{Bool}, f::Int)
    o = topo.faces[f].cells[1]
    @inbounds while !active[o]
        cf = topo.cells[o].faces
        g = cf[1] == f ? cf[2] : cf[1]
        owner, nb = topo.faces[g].cells
        (nb == o && owner != 0) || return 0
        f, o = g, owner
    end
    return f
end

# In more dimensions a boundary face bounds the live cells while its owner is live.
@inline live_face(topo::MeshTopology, active::AbstractVector{Bool}, f::Int) =
    active[topo.faces[f].cells[1]] ? f : 0

"""
	Mesh{D,TopT}

A mesh: its topology and the reference positions of its nodes, the positions
at which the problem's initial conditions are evaluated.
"""
struct Mesh{D,TopT<:MeshTopology{D}}
    topology::TopT
    positions::Vector{SVector{D,Float64}}
end

"""
	retag_interior(mesh, tags) -> Mesh

A copy of `mesh` whose interior faces `f` carry `tags[f]` where it is not
`nothing`; every other face, the nodes and the positions as they are.
"""
function retag_interior(mesh::Mesh, tags::AbstractVector)
    t = mesh.topology
    faces = map(eachindex(t.faces)) do f
        face = t.faces[f]
        tags[f] === nothing && return face
        face.cells[2] == 0 && throw(
            ArgumentError("face $f is a boundary face; only interior faces are retagged"),
        )
        return typeof(face)(face.nodes, face.cells, tags[f])
    end
    topology = typeof(t)(
        t.coordinates,
        faces,
        t.cells,
        t.n_nodes,
        t.boundary_tags,
        t.pinned,
        t.lagrangian,
        t.cross_section,
        t.reference_length,
        t.material_axis,
        t.columns,
    )
    return Mesh(topology, mesh.positions)
end
