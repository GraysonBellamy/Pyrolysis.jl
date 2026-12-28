using Test
using LinearAlgebra
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: MeshGeometry
using Pyrolysis.Closures
using Pyrolysis.Closures: NoCorrection
using Pyrolysis.Integration: setup, PreparedProblem

# What holds the nodes of a moving mesh: pinned tags, slip walls, symmetry planes
# and the axis, each a subspace the node's velocity keeps to, and under the column
# closure one hold per line of nodes, at one of its ends.

const _X = range(0.0, 0.02; length = 5)
const _Z = range(0.0, 0.01; length = 9)

_shear(x) = SVector(x[1] + 0.3x[2], x[2])
# Bends the side x = 0 into a parabola.
_curve(x) = SVector(x[1] + 0.1x[2]^2, x[2])

# The tags of a planar box by the axis and the side of a cell's face.
_box_tag(i, k, s) = ((:left, :right), (:bottom, :top))[k][s+1]
_cells(mesh) = [c.nodes for c in mesh.topology.cells]

# One inert solid on `mesh`, adiabatic on every side that is no symmetry plane, set up
# on a moving mesh.
function _moving(mesh; symmetry = (), options...)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0)
    tags = [t for t in boundary_tags(mesh.topology) if !(t in symmetry) && t !== :axis]
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :solid, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{Tuple(tags)}(Tuple(AdiabaticBC() for _ in tags)),
            symmetry = symmetry,
        ),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    return setup(problem; use_ale = true, options...)
end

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

# The nodes of the faces tagged `tag`, in the order of the faces.
_tag_nodes(topo, tag) =
    unique(nd for f in boundary_faces(topo, tag) for nd in topo.faces[f].nodes)

# The projector on the subspace node `nd` may move in, whichever form holds it.
_projector(closure, nd) = _projector(closure.free, nd)
_projector(free::NodeDirections, nd) = free.projector[nd]
_projector(free::BitVector, nd) =
    SMatrix{2,2,Float64}(Diagonal(SVector(free[2nd-1], free[2nd])))

# ============================================================================
# Symmetry planes
# ============================================================================

function _oblique_plane()
    slanted = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]; transform = _shear)
    options = (symmetry = (:left,), slip = (:bottom => 2,), closure = :potential)
    cp = _moving(slanted; options...)
    @test cp isa PreparedProblem
    closure, topo = cp.def.closure, cp.def.setup.topology
    @test closure.free isa NodeDirections
    # The side runs along (0.3, 1): its nodes keep the motion along it and lose the
    # motion across it; the one at its foot is pinned, so at rest.
    across = SVector(1.0, -0.3) / sqrt(1.09)
    along = SVector(0.3, 1.0) / sqrt(1.09)
    left = _tag_nodes(topo, :left)
    @test sort(left) == [1, 5, 9]
    off = maximum(nd -> norm(_projector(closure, nd) * across), left)
    kept = maximum(nd -> norm(_projector(closure, nd) * along - along), setdiff(left, 1))
    @info "projectors on an oblique symmetry plane" off kept
    @test off <= 1e-12
    @test kept <= 1e-12
    @test iszero(_projector(closure, 1))

    # A plane normal to a coordinate axis holds that component in the flags form.
    box = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0])
    cp = _moving(box; options...)
    free = cp.def.closure.free
    @test free isa BitVector
    for nd = 1:n_nodes(cp.def.setup.topology)
        nd in cp.def.setup.topology.pinned && continue
        @test free[2nd-1] == !(nd in left)
        @test free[2nd]
    end

    curved = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]; transform = _curve)
    @test _refusal(() -> _moving(curved; options...)) ==
          "the symmetry tag :left is not a plane: a symmetry face of a moving mesh must be"
    still = PrescribedCorrection((x, t) -> zero(x))
    @test _refusal(() -> _moving(slanted; symmetry = (:left,), correction = still)) ==
          "the symmetry tag :left is not normal to a coordinate axis: under a " *
          "prescribed mesh velocity a symmetry face must be"
end

@testset "a symmetry plane of a moving mesh holds its normal, at any angle" begin
    _oblique_plane()
end

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# A sector of a charring solid from 0 to 60° between two symmetry planes, its inner
# circle pinned and insulated and its outer one heated, from a temperature that is
# not symmetric in the angle, so that nothing but the planes' holds keeps their nodes
# on them under the potential closure.
function _sector()
    wood = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 0.0,
        ρ = 300.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    charring = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    heated =
        RadiativeFluxBC(5e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)
    return PyrolysisProblem(
        mesh = sector_mesh(
            range(0.01, 0.02; length = 7),
            range(0.0, π / 3; length = 6);
            pinned = (:inner,),
        ),
        material = Material(
            name = :wood,
            components = (wood, char, gas),
            reactions = (charring,),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (outer = heated, inner = AdiabaticBC()),
            symmetry = (:start, :stop),
        ),
        T_initial = x -> 600.0 + 5e3 * (x[1] + x[2]),
        ξ_initial = [x -> 450.0, x -> 30.0, x -> 0.5],
        tspan = (0.0, 400.0),
    )
end

# The largest displacement of a plane's node normal to its plane over the largest
# radial displacement of any node, read at the first output whose mean recession of
# the outer circle reaches a tenth of the radius. The largest ratio over the whole
# window is printed beside it: once the solid has stopped the nodes drift by the
# round-off of the stages' solves, which the bound does not describe.
function _plane_nodes_stay(closure)
    problem = _sector()
    sol = solve(problem; use_ale = true, closure, saveat = collect(0.0:5.0:400.0))
    @test sol.t[end] == 400.0
    topo, x0 = problem.mesh.topology, problem.mesh.positions
    planes = (
        (_tag_nodes(topo, :start), SVector(0.0, 1.0)),
        (_tag_nodes(topo, :stop), SVector(-sin(π / 3), cos(π / 3))),
    )
    outer = _tag_nodes(topo, :outer)
    ratios = map(2:length(sol.t)) do k
        x = snapshot(sol, k).x
        off = maximum(
            maximum(abs(dot(x[nd] - x0[nd], normal)) for nd in nodes) for
            (nodes, normal) in planes
        )
        off / maximum(abs(norm(x[nd]) - norm(x0[nd])) for nd in eachindex(x0))
    end
    recession = map(2:length(sol.t)) do k
        x = snapshot(sol, k).x
        sum(1 - norm(x[nd]) / 0.02 for nd in outer) / length(outer)
    end
    at = findfirst(>=(0.1), recession)
    @test at !== nothing
    at === nothing && return nothing
    @info "a sector's plane nodes off their planes, $(closure) closure" time = sol.t[at+1] ratio =
        ratios[at] worst_over_the_window = maximum(ratios)
    @test ratios[at] <= 1e-12
    return nothing
end

if !_fast()
    @testset "a sector between two symmetry planes keeps its plane nodes on their planes: $(closure)" for closure in
                                                                                                          (
        :column,
        :potential,
    )
        _plane_nodes_stay(closure)
    end
end

# A slab of 8 × 8 cells turned by 30° with its columns, nothing pinned and its base a
# symmetry plane normal to them: the plane holds the one direction a node of the base
# has, which leaves it exactly none.
function _turned_slab_on_a_plane()
    R = @SMatrix [cosd(30) -sind(30); sind(30) cosd(30)]
    box = box_mesh(range(0.0, 0.02; length = 9), range(0.0, 0.01; length = 9))
    turned = cell_mesh(
        [R * p for p in box.positions],
        _cells(box);
        tag = _box_tag,
        pinned = (),
        columns = fill(R * SVector(0.0, 1.0), length(box.positions)),
    )
    cp = _moving(turned; symmetry = (:bottom,), closure = :column)
    closure, topo = cp.def.closure, cp.def.setup.topology
    base = sort(_tag_nodes(topo, :bottom))
    @test base == 1:9
    @test isempty(topo.pinned)
    @test closure.free isa NodeDirections
    @test findall(nodes_at_rest(closure, topo)) == base
    for nd in base
        @test closure.free.projector[nd] == zero(SMatrix{2,2,Float64})
    end
end

@testset "a slab whose columns are turned by 30°, held on a symmetry plane normal to them with nothing pinned, holds its base at rest" begin
    _turned_slab_on_a_plane()
end

# ============================================================================
# One hold per line of nodes
# ============================================================================

_slab(; options...) = box_mesh(_X, _Z; options...)

# The slab's nodes and cells, declaring what they are asked to.
_declared(; options...) =
    cell_mesh(_slab().positions, _cells(_slab()); tag = _box_tag, options...)

const _ONE_HOLD = ": under the column closure every line has one, at one of its ends"
const _NO_HOLD =
    " has no node at rest: under the column closure one end of every line is held, by a " *
    "pinned tag, a symmetry plane or the axis"
const _UNDECLARED = "the column closure needs a mesh that declares its columns (`columns` of its generator)"

function _refused_holds()
    refusal(mesh; options...) = _refusal(() -> _moving(mesh; closure = :column, options...))
    line = "the line of nodes from node 1 (:bottom) to node 41 (:top)"
    # A held side takes the whole of its line, a held top the line's other end.
    side = "$line has 9 nodes at rest, held by :left$_ONE_HOLD"
    @test refusal(_slab(pinned = (:bottom, :left))) == side
    @test refusal(_slab(); slip = (:left => 2,)) == side
    @test refusal(_slab(pinned = (:bottom, :top))) ==
          "$line has 2 nodes at rest, held by :top$_ONE_HOLD"
    @test refusal(_slab(pinned = ())) == line * _NO_HOLD

    sector = sector_mesh(range(0.01, 0.02; length = 5), range(0.0, π / 3; length = 5))
    @test isempty(sector.topology.pinned)
    @test refusal(sector) ==
          "the line of nodes from node 1 (:inner) to node 5 (:outer)" * _NO_HOLD
    # Columns along the first axis over a base pinned along its whole length.
    @test refusal(_declared(columns = 1)) ==
          "the line of nodes from node 1 (:left) to node 5 (:right) has 5 nodes at " *
          "rest, held by :bottom$_ONE_HOLD"

    @test refusal(_declared()) == _UNDECLARED
    ring = annulus_mesh(range(0.01, 0.02; length = 5), 24; pinned = (:inner,))
    @test refusal(ring) == _UNDECLARED
end

# The set-up accepted, its nodes at rest `held`, which are the first nodes of the
# mesh's lines, one each.
function _held_at(held, mesh; options...)
    cp = _moving(mesh; closure = :column, options...)
    @test cp isa PreparedProblem
    topo = cp.def.setup.topology
    rest = nodes_at_rest(cp.def.closure, topo)
    @test findall(rest) == held
    (; lines) = node_lines(topo, mesh.positions; at_rest = rest)
    @test sort(first.(lines)) == held
    return nothing
end

function _accepted_holds()
    # On a symmetry plane, upside down, and as a list of cells.
    _held_at(1:5, _slab(pinned = ()); symmetry = (:bottom,))
    _held_at(41:45, _slab(pinned = (:top,)))
    _held_at(1:5, _declared(columns = 2))
    # Radial columns start on the axis, which nothing pins; axial ones on the base.
    r, z = range(0.0, 0.01; length = 9), range(0.0, 0.01; length = 5)
    radial = box_mesh(r, z; coordinates = Cylindrical(), columns = 1)
    @test isempty(radial.topology.pinned)
    _held_at(1:9:37, radial)
    _held_at(1:5, _slab(coordinates = Cylindrical()))
    sector = sector_mesh(
        range(0.01, 0.02; length = 5),
        range(0.0, π / 3; length = 5);
        pinned = (:inner,),
    )
    _held_at(1:5:21, sector)
    x = range(0.0, 0.01; length = 3)
    _held_at(1:9, box_mesh(x, x, range(0.0, 0.01; length = 4)))
end

@testset "the column closure holds every line of nodes at one end" begin
    _refused_holds()
    _accepted_holds()
end

# On the sheared box every column runs along (0.3, 1): the side contains its columns,
# and the top crosses them at an angle.
function _oblique_walls()
    slanted = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]; transform = _shear)
    topo = slanted.topology
    n = first(nd for nd in _tag_nodes(topo, :top) if !(nd in topo.pinned))
    @test _refusal(() -> _moving(slanted; symmetry = (:top,), closure = :column)) ==
          "the column at node $n crosses the wall :top obliquely: under the column " *
          "closure a wall holds the columns it contains in its plane, or the end of " *
          "the columns normal to it at rest"
    _held_at(1:4, slanted; symmetry = (:left,))
    @test _refusal(() -> _moving(slanted; slip = (:left => 3,), closure = :column)) ==
          "a slip wall fixes a component in 1:2"
end

@testset "the column closure refuses a wall oblique to its columns" begin
    _oblique_walls()
end

# ============================================================================
# The balance rows
# ============================================================================

function _balance_rows_of_a_line()
    box = _slab()
    topo = box.topology
    @test _refusal(() -> BalanceRowClosure(topo; correction = NoCorrection())) ==
          "the balance rows are a line's: this mesh has more dimensions"
    correction = PrescribedCorrection((x, t) -> 0.1x)
    @test _refusal(() -> BalanceRowClosure(topo; correction, lateral = 1.0)) ==
          "a prescribed mesh velocity takes no variable cross section"
    @test !hasfield(BalanceRowClosure, :ties)

    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, box.positions), topo.cross_section, topo)
    @test rank_check(BalanceRowClosure(topo; correction), topo, g)
    @test _refusal(() -> _moving(box; closure = :balance)) ==
          "closure must be :column or :potential, got :balance"
end

@testset "the balance rows are a line's: a mesh of more dimensions takes a prescribed mesh velocity alone" begin
    _balance_rows_of_a_line()
end
