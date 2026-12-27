using Test
using LinearAlgebra
using Random
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Integration: setup

# The columns of a mesh are the lines of nodes the solid moves along: a
# generator declares them, `cell_mesh` takes and checks a declaration, and
# `node_lines` lists the lines and the columns of cells between them.

const _X = range(0.0, 0.02; length = 5)
const _Z = range(0.0, 0.01; length = 9)
_slab(; options...) = box_mesh(_X, _Z; options...)

_shear(x) = SVector(x[1] + 0.3x[2], x[2])
_turn(x) = SVector(-x[2], x[1])
# Moves the nodes inside the slab, so that its lines of nodes bend.
_bend(x) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)

_cells(mesh) = [c.nodes for c in mesh.topology.cells]

# The tags of a planar box by the axis and the side of a cell's face.
_box_tag(i, k, s) = ((:left, :right), (:bottom, :top))[k][s+1]

# The message of the `ArgumentError` that `build` throws; anything else it does
# is described in words that match no refusal.
function _refusal(build)
    try
        build()
    catch err
        return err isa ArgumentError ? err.msg : "not an ArgumentError: $(typeof(err))"
    end
    return "accepted"
end

const _BENT = "the mesh's lines of nodes are not straight columns"

# The direction a topology declares at node `n`.
_direction(topo::MeshTopology{D}, n) where {D} =
    topo.columns isa Int ? SVector(ntuple(i -> i == topo.columns ? 1.0 : 0.0, D)) :
    topo.columns[n]

function _box_declarations()
    x, y, z = 0:0.5:1.0, 0:0.25:1.0, 0:0.5:1.0
    at(mesh, k, value) = findall(p -> p[k] == value, mesh.positions)

    # The last axis unless another is asked for, and the side it starts from pinned.
    m = box_mesh(x, y)
    @test m.topology.columns === 2
    @test m.topology.pinned == at(m, 2, 0.0)
    m = box_mesh(x, y; columns = 1)
    @test m.topology.columns === 1
    @test m.topology.pinned == at(m, 1, 0.0)
    m = box_mesh(x, y, z)
    @test m.topology.columns === 3
    @test m.topology.pinned == at(m, 3, 0.0)
    m = box_mesh(x, y, z; columns = 2)
    @test m.topology.columns === 2
    @test m.topology.pinned == at(m, 2, 0.0)
    @test box_mesh(x, y; columns = 1, pinned = (:top,)).topology.pinned ==
          at(box_mesh(x, y), 2, 1.0)

    # Radial columns start from the axis, which no pin needs to hold, or from the
    # inner wall of a hollow cylinder.
    m = box_mesh(x, y; coordinates = Cylindrical(), columns = 1)
    @test m.topology.columns === 1
    @test isempty(m.topology.pinned)
    m = box_mesh(1.0:0.5:2.0, y; coordinates = Cylindrical(), columns = 1)
    @test m.topology.columns === 1
    @test m.topology.pinned == at(m, 1, 1.0)
    m = box_mesh(x, y; coordinates = Cylindrical())
    @test m.topology.columns === 2
    @test m.topology.pinned == at(m, 2, 0.0)

    # An axis the box does not have.
    for columns in (0, 3)
        @test occursin(
            "the columns run along an axis in 1:2",
            _refusal(() -> box_mesh(x, y; columns)),
        )
    end
    # A box of hexahedra has no axis of revolution, whichever columns it is asked for.
    for options in ((;), (; columns = 1))
        @test occursin(
            "a mesh of hexahedra is planar",
            _refusal(() -> box_mesh(x, y, z; coordinates = Cylindrical(), options...)),
        )
    end
end

@testset "a box declares the lines along its last axis as its columns, or those along the axis it is asked for" begin
    _box_declarations()
end

function _transformed_box_declarations()
    # The stretch and the quarter turn keep the lines along a coordinate axis.
    @test _slab(transform = x -> SVector(2x[1], 100x[2]^2)).topology.columns === 2
    @test _slab(transform = _turn).topology.columns === 1

    # The shear maps every line along the second axis to one along (0.3, 1).
    columns = _slab(transform = _shear).topology.columns
    @test columns isa Vector{SVector{2,Float64}}
    @test length(columns) == length(_X) * length(_Z)
    exact = normalize(SVector(0.3, 1.0))
    println(
        "largest deviation of a sheared box's directions: ",
        maximum(d -> norm(d - exact), columns),
    )
    @test all(d -> isapprox(d, exact; rtol = 1e-14), columns)

    bent = _slab(transform = _bend)
    @test bent.topology.columns === nothing
    @test bent.topology.pinned == eachindex(_X)
    @test occursin(
        "the mesh's lines of nodes along axis 2 are not straight columns",
        _refusal(() -> _slab(transform = _bend, columns = 2)),
    )
end

@testset "a box moved by a transform declares the chords of its lines, the axis they all run along, or none where they bend" begin
    _transformed_box_declarations()
end

function _cell_mesh_declarations()
    box = box_mesh(0:0.5:1.0, 0:0.5:1.0)
    declared(; options...) =
        cell_mesh(box.positions, _cells(box); tag = _box_tag, options...).topology.columns
    @test declared(columns = 2) === 2
    @test declared(columns = fill(SVector(0.0, 2.0), 9)) == fill(SVector(0.0, 1.0), 9)
    @test declared(columns = nothing) === nothing
    @test declared() === nothing

    @test occursin(
        "the columns need one direction per node, 9 of them",
        _refusal(() -> declared(columns = fill(SVector(0.0, 1.0), 8))),
    )
    for d in (SVector(0.0, 0.0), SVector(0.0, NaN))
        columns = [n == 4 ? d : SVector(0.0, 1.0) for n = 1:9]
        @test occursin(
            "the column's direction at node 4 is zero or not finite",
            _refusal(() -> declared(; columns)),
        )
    end
    @test occursin(
        "the columns run along an axis in 1:2",
        _refusal(() -> declared(columns = 3)),
    )
end

@testset "cell_mesh takes its columns as an axis, as one direction per node or not at all" begin
    _cell_mesh_declarations()
end

function _bent_declarations()
    # Bent lines, declared by the axis or by the chord between each node's
    # neighbours on its line.
    bent = _slab(transform = _bend)
    n_x, n_z = length(_X), length(_Z)
    node(i, j) = bent.positions[i+(j-1)*n_x]
    chords = [node(i, min(j + 1, n_z)) - node(i, max(j - 1, 1)) for j = 1:n_z for i = 1:n_x]
    for columns in (2, chords)
        @test occursin(
            "$_BENT: at cell 1 a motion along the columns declared would sweep a side " *
            "that lies between two of them",
            _refusal(
                () -> cell_mesh(bent.positions, _cells(bent); tag = _box_tag, columns),
            ),
        )
    end

    # One node's direction turned by θ. Node 9 is a corner of cell 4 alone and not
    # its first, so the direction is read at every corner of a side. A side may
    # be off its column by 1e-10 of its length.
    box = box_mesh(0:0.5:1.0, 0:0.5:1.0)
    turned(θ) = cell_mesh(
        box.positions,
        _cells(box);
        tag = _box_tag,
        columns = [n == 9 ? SVector(sin(θ), cos(θ)) : SVector(0.0, 1.0) for n = 1:9],
    )
    @test occursin("$_BENT: at cell 4 ", _refusal(() -> turned(0.1)))
    @test occursin("$_BENT: at cell 4 ", _refusal(() -> turned(1e-8)))
    @test turned(1e-12).topology.columns isa Vector{SVector{2,Float64}}

    # The sides of a hexahedron are held to the same test.
    @test box_mesh(0:0.5:1.0, 0:0.5:1.0, 0:0.25:1.0).topology.columns === 3
end

@testset "a declaration whose lines of nodes are not straight columns is refused at the cell where they are not" begin
    _bent_declarations()
end

function _polar_declarations()
    deviation = 0.0
    for (r, θ) in (
        (range(0.01, 0.02; length = 7), range(0.0, 1.0; length = 7)),
        (range(0.01, 0.02; length = 5), range(0.0, π / 3; length = 5)),
    )
        mesh = sector_mesh(r, θ)
        columns = mesh.topology.columns
        @test columns isa Vector{SVector{2,Float64}}
        rays = [p / norm(p) for p in mesh.positions]
        @test length(columns) == length(rays)
        @test all(isapprox.(columns, rays; rtol = 1e-15))
        deviation = max(deviation, maximum(norm.(columns .- rays)))
    end
    println("largest deviation of a sector's directions from its rays: ", deviation)

    # The sides on the circles of a cell that spans a half turn run along the rays.
    @test sector_mesh([0.01, 0.015], [0.0, π]).topology.columns === nothing
    @test annulus_mesh(range(0.01, 0.02; length = 5), 24).topology.columns === nothing
    @test line_mesh([0.0, 0.5, 1.0]).topology.columns === nothing
end

@testset "a sector declares its rays, but where a cell spans a half turn; an annulus and a line declare none" begin
    _polar_declarations()
end

# The lines and columns of `mesh`, checked for what holds on every mesh: each
# node on one line, each cell in one column of cells that share faces, and each
# line in order along the direction at its first node or from its end at rest.
function _checked_lines(mesh; at_rest = nothing)
    topo, x = mesh.topology, mesh.positions
    found = node_lines(topo, x; at_rest)
    @test sort(reduce(vcat, found.lines; init = Int[])) == 1:n_nodes(topo)
    @test sort(reduce(vcat, found.cells; init = Int[])) == 1:n_cells(topo)
    @test length(found.tags) == length(found.lines)
    neighbours = Set(f.cells for f in topo.faces)
    for column in found.cells, k = 2:length(column)
        @test minmax(column[k-1], column[k]) in neighbours
    end
    for line in found.lines
        if at_rest === nothing
            d = _direction(topo, line[1])
            @test all(k -> dot(x[line[k]] - x[line[k-1]], d) > 0, 2:length(line))
        else
            @test at_rest[line[1]] && !at_rest[line[end]]
        end
    end
    return found
end

_marked(mesh, nodes) = [n in nodes for n = 1:n_nodes(mesh.topology)]

function _lines_of_generated_meshes()
    # Five lines of nine nodes and four columns of eight cells, numbered along the
    # first axis fastest.
    up = [collect(n:5:(n+40)) for n = 1:5]
    stack = [collect(c:4:(c+28)) for c = 1:4]
    box = _slab()
    found = _checked_lines(box)
    @test found.lines == up
    @test found.lines[1] == [1, 6, 11, 16, 21, 26, 31, 36, 41]
    @test found.tags == fill((:bottom, :top), 5)
    @test found.cells == stack
    @test found.cells[1] == [1, 5, 9, 13, 17, 21, 25, 29]

    # Held at its top, each line and each column of cells starts there.
    found = _checked_lines(box; at_rest = _marked(box, 41:45))
    @test found.lines == reverse.(up)
    @test found.tags == fill((:top, :bottom), 5)
    @test found.cells == reverse.(stack)

    # Radial columns from the axis.
    found = _checked_lines(box_mesh(_Z, _X; coordinates = Cylindrical(), columns = 1))
    @test found.lines == [collect(n:(n+8)) for n = 1:9:37]
    @test found.tags == fill((:axis, :right), 5)
    @test found.cells == [collect(c:(c+7)) for c = 1:8:25]

    # The rays of a sector.
    found = _checked_lines(
        sector_mesh(range(0.01, 0.02; length = 5), range(0.0, π / 3; length = 5)),
    )
    @test found.lines == [collect(n:(n+4)) for n = 1:5:21]
    @test found.tags == fill((:inner, :outer), 5)
    @test found.cells == [collect(c:(c+3)) for c = 1:4:13]

    # Hexahedra: a line at each of the nine nodes of the base.
    found = _checked_lines(box_mesh(0:0.5:1.0, 0:0.5:1.0, range(0.0, 1.0; length = 4)))
    @test found.lines == [collect(n:9:(n+27)) for n = 1:9]
    @test found.tags == fill((:bottom, :top), 9)
    @test found.cells == [collect(c:4:(c+8)) for c = 1:4]

    # Turned by a quarter, the box's lines run against the axis it declares, and
    # from its bottom where that is at rest.
    turned = _slab(transform = _turn)
    found = _checked_lines(turned)
    @test found.lines == reverse.(up)
    @test found.tags == fill((:top, :bottom), 5)
    @test found.cells == reverse.(stack)
    found = _checked_lines(turned; at_rest = _marked(turned, 1:5))
    @test found.lines == up
    @test found.tags == fill((:bottom, :top), 5)
    @test found.cells == stack

    ring = annulus_mesh(range(0.01, 0.02; length = 5), 24)
    @test occursin(
        "the mesh declares no columns",
        _refusal(() -> node_lines(ring.topology, ring.positions)),
    )
end

@testset "the lines of nodes along the columns and the columns of cells between them" begin
    _lines_of_generated_meshes()
end

# An inert solid at rest on `mesh`, every boundary adiabatic.
function _inert(mesh)
    tags = Tuple(boundary_tags(mesh.topology))
    return PyrolysisProblem(
        mesh = mesh,
        material = Material(
            name = :inert,
            components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2),),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{tags}(map(_ -> AdiabaticBC(), tags)),
        ),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
end

function _kept_declarations()
    for (mesh, form) in (
        (box_mesh(0:0.01:0.02, 0:0.005:0.01), Int),
        (
            sector_mesh([0.01, 0.015, 0.02], [0.0, 0.3, 0.6]; pinned = (:inner,)),
            Vector{SVector{2,Float64}},
        ),
    )
        columns = mesh.topology.columns
        @test columns isa form
        tags = Any[nothing for _ = 1:n_faces(mesh.topology)]
        tags[findfirst(f -> f.cells[2] != 0, mesh.topology.faces)] = :seam
        retagged = retag_interior(mesh, tags)
        @test interior_tags(retagged.topology) == [:seam]
        @test retagged.topology.columns == columns
        problem = _inert(mesh)
        for use_ale in (true, false)
            topo =
                setup(problem; use_ale, closure = use_ale ? :potential : nothing).def.setup.topology
            @test is_fixed(topo) == !use_ale
            @test topo.columns == problem.mesh.topology.columns
        end
    end
end

@testset "a mesh's columns survive its retagging, and a solve's topology holds them" begin
    _kept_declarations()
end

function _lines_under_a_random_numbering()
    box = _slab()
    topo = box.topology
    rng = MersenneTwister(20)
    # The box's node and cell behind each number of the shuffled mesh.
    node = randperm(rng, n_nodes(topo))
    cell = randperm(rng, n_cells(topo))
    number = invperm(node)
    mesh = cell_mesh(
        box.positions[node],
        [map(n -> number[n], topo.cells[c].nodes) for c in cell];
        tag = (i, k, s) -> topo.faces[topo.cells[cell[i]].faces[2k-1+s]].tag,
        columns = 2,
    )
    expected = node_lines(topo, box.positions)
    found = _checked_lines(mesh)
    # The numbering orders the list of lines, and nothing else.
    @test length(found.lines) == length(expected.lines)
    @test Set(zip([node[line] for line in found.lines], found.tags)) == Set(zip(expected.lines, expected.tags))
    @test length(found.cells) == length(expected.cells)
    @test Set(cell[column] for column in found.cells) == Set(expected.cells)
end

@testset "the lines of nodes of a mesh numbered at random are the lines of the same mesh in the generator's numbering" begin
    _lines_under_a_random_numbering()
end

@testset "a meridian section's topology is `MeridianTopology`" begin
    @test Pyrolysis.Meshes.MeridianTopology === MeshTopology{2,Cylindrical}
    @test :MeridianTopology in names(Pyrolysis.Meshes)
    @test box_mesh(0:1.0, 0:1.0; coordinates = Cylindrical()).topology isa MeridianTopology
    @test !(box_mesh(0:1.0, 0:1.0).topology isa MeridianTopology)
end

function _reversed_direction()
    box = box_mesh(0:0.5:1.0, 0:0.5:1.0)
    mesh = cell_mesh(
        box.positions,
        _cells(box);
        tag = _box_tag,
        columns = [SVector(0.0, n == 2 ? -1.0 : 1.0) for n = 1:9],
    )
    expected = node_lines(box.topology, box.positions).lines
    lines = node_lines(mesh.topology, mesh.positions).lines
    @test Set(Set.(lines)) == Set(Set.(expected))
    # The direction at the end of a line with the lower number orders it: node 2
    # points down its line, from node 8.
    @test lines == [[1, 4, 7], [8, 5, 2], [3, 6, 9]]
    # Nodes at rest order the lines whatever the sign of a direction.
    held = node_lines(mesh.topology, mesh.positions; at_rest = _marked(mesh, 1:3))
    @test held.lines == [[1, 4, 7], [2, 5, 8], [3, 6, 9]]
    @test held.tags == fill((:bottom, :top), 3)
end

@testset "a column's direction reversed at a node declares the same columns" begin
    _reversed_direction()
end

function _closed_lines()
    n_r, n_θ = 3, 8
    ring = annulus_mesh(range(0.01, 0.02; length = n_r), n_θ)
    x = ring.positions
    tangents = [SVector(-p[2], p[1]) / norm(p) for p in x]
    # Each node's chord to the next node around its circle.
    chords = [x[mod1(n + n_r, n_r * n_θ)] - x[n] for n in eachindex(x)]
    for columns in (tangents, chords)
        @test occursin(
            "are not straight columns",
            _refusal(
                () -> cell_mesh(
                    x,
                    _cells(ring);
                    tag = (i, k, s) -> s == 0 ? :inner : :outer,
                    columns,
                ),
            ),
        )
    end
end

@testset "lines of nodes that close on themselves are not straight columns" begin
    _closed_lines()
end
