using Test
using LinearAlgebra
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: MeshGeometry
using Pyrolysis.Closures: PotentialClosure, NodeDirections
using Pyrolysis.Integration: setup, _slip_holds

# The walls a moving mesh slides along: a wall holds a velocity component `k`, or with
# `:normal` the normal its faces share, and nothing else.

_nodes(n, ℓ) = collect(range(0.0, ℓ; length = n + 1))
_slab(; options...) = box_mesh(_nodes(4, 0.02), _nodes(8, 0.01); options...)
# Its rays are the columns: `:start` along the first axis, `:stop` at 60° to it.
_sector() = sector_mesh(0.01 .+ _nodes(4, 0.01), _nodes(4, π / 3); pinned = (:inner,))

# An inert solid on the moving `mesh`, every side adiabatic.
function _setup(mesh; options...)
    solid = SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2)
    tags = Tuple(boundary_tags(mesh.topology))
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :inert, components = (solid,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{tags}(map(_ -> AdiabaticBC(), tags)),
        ),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    return setup(problem; use_ale = true, options...)
end
_closure(mesh; options...) = _setup(mesh; options...).def.closure

# The geometry of `mesh` at its reference positions.
function _geometry(mesh)
    topo = mesh.topology
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, mesh.positions), topo.cross_section, topo)
    return g
end

# What tells two closures of a mesh apart: the type, the free components or the
# projectors of the nodes' free subspaces, and the cells' weights.
_free(closure) = closure.free isa NodeDirections ? closure.free.projector : closure.free
_identity(closure::PotentialClosure) =
    (typeof(closure), _free(closure), closure.cell_weight)
_same(a, b) = isequal(_identity(a), _identity(b))

# The outward unit normal of boundary face `f` from its two nodes, in extended
# precision: normal to the side, away from the middle of its cell.
function _outward(mesh, f)
    face = mesh.topology.faces[f]
    a, b = (big.(mesh.positions[n]) for n in face.nodes)
    corners = mesh.topology.cells[face.cells[1]].nodes
    middle = sum(n -> big.(mesh.positions[n]), corners) / length(corners)
    side = b - a
    n = SVector(side[2], -side[1]) / norm(side)
    return dot(n, a - middle) > 0 ? n : -n
end

function _shared_normal()
    sector = _sector()
    topo = sector.topology
    g = _geometry(sector)
    rays = (:start => :normal, :stop => :normal)
    start, stop = _slip_holds(rays, topo, g)
    faces = boundary_faces(topo, :stop)
    normal = g.face_normal[first(faces)]
    @test start === (:start => 2)
    @test first(stop) === :stop
    @test isequal(last(stop), normal)

    # Each face's normal is that of the straight side between its two nodes.
    distance = maximum(faces) do f
        n, exact = g.face_normal[f], _outward(sector, f)
        maximum(k -> Float64(abs(n[k] - exact[k]) / eps(n[k])), 1:2)
    end
    @info "the normals of the :stop faces against their nodes" normal distance_ulp =
        distance
    @test distance <= 4

    # The closure's own constructor takes the hold written out.
    closure = _closure(sector; closure = :potential, slip = rays)
    @test closure.free isa NodeDirections
    moving = _setup(sector; closure = :potential).def.setup.topology
    @test _same(closure, PotentialClosure(moving; slip = (:start => 2, :stop => normal)))
    @test !_same(closure, _closure(sector; closure = :potential))

    # The columns run along the rays, which hold them in no direction they move in.
    column = _closure(sector; closure = :column, slip = (:stop => :normal,))
    @test _same(column, _closure(sector; closure = :column))

    # Walls normal to an axis hold its component.
    sides(held) =
        _closure(_slab(); closure = :potential, slip = (:left => held, :right => held))
    @test sides(:normal).free isa BitVector
    @test _same(sides(:normal), sides(1))
end

@testset "a slip wall written `:normal` holds the normal its faces share" begin
    _shared_normal()
end

function _refused_vectors()
    slab = _slab()
    refusal(tag, held) = ArgumentError(
        "the slip wall :$tag holds `$(repr(held))`: a slip wall holds a component `k` or " *
        "`:normal`, the normal every face of the tag shares, and no vector written out",
    )
    for slip in (
        (:left => SVector(-1.0, 0.0), :right => SVector(1.0, 0.0)),
        (:right => (1.0, 1.0),),
        (:right => (0.0, 0.5),),
        (:right => (0.0, 0.0),),
        (:right => (1.0, 0.0, 0.0),),
    )
        @test_throws refusal(first(slip)...) _setup(slab; closure = :potential, slip)
    end
end

@testset "a slip wall written as a vector is refused by name" begin
    _refused_vectors()
end

# The slab turned rigidly by `δ` radians about its corner. Its columns stay straight,
# so it declares them; the potential closure is named, under which the wall's hold
# alone decides between the components and the directions.
function _turned_wall(δ)
    turn(x) = SVector(cos(δ) * x[1] - sin(δ) * x[2], sin(δ) * x[1] + cos(δ) * x[2])
    slab = _slab(transform = turn)
    @test slab.topology.columns isa AbstractVector
    g = _geometry(slab)
    faces = boundary_faces(slab.topology, :right)
    normal = g.face_normal[first(faces)]
    slip = (:right => :normal,)
    hold = last(only(_slip_holds(slip, slab.topology, g)))
    off = maximum(f -> 1 - abs(g.face_normal[f][1]), faces)
    @info "a wall turned off the first axis" δ off hold
    return (; off, hold, normal, closure = _closure(slab; closure = :potential, slip))
end

function _near_an_axis()
    # A normal counts as an axis where its component there is within 1e-12 of one.
    near = _turned_wall(1e-6)
    @test 0 < near.off <= 1e-12
    @test near.hold === 1
    @test near.closure.free isa BitVector
    past = _turned_wall(1e-5)
    @test past.off > 1e-12
    @test isequal(past.hold, past.normal)
    @test past.closure.free isa NodeDirections
end

@testset "a wall a little off a coordinate axis keeps its own normal" begin
    _near_an_axis()
end

function _refused_symbols()
    @test_throws ArgumentError(
        "the slip wall :outer is not a plane: `:outer => :normal` holds the normal every " *
        "face of the tag shares",
    ) _setup(_sector(); closure = :potential, slip = (:outer => :normal,))
    @test_throws ArgumentError(
        "the slip wall :right holds `:tangent`: a slip wall holds a component `k` or " *
        "`:normal`",
    ) _setup(_slab(); closure = :potential, slip = (:right => :tangent,))
end

@testset "a slip wall that is no plane, or holds an unknown symbol, is refused by name" begin
    _refused_symbols()
end

function _refused_components()
    outside = ArgumentError("a slip wall fixes a component in 1:2")
    slab, sector = _slab(), _sector()
    @test_throws outside _setup(slab; closure = :potential, slip = (:left => 3,))
    @test_throws outside _setup(slab; closure = :column, slip = (:left => 3,))
    # The sector's columns are directions node by node.
    @test_throws outside _setup(sector; closure = :column, slip = (:stop => 3,))
end

@testset "a slip wall's component is one of the mesh's axes, through `setup`" begin
    _refused_components()
end
