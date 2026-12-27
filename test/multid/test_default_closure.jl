using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Closures: BalanceRowClosure, PotentialClosure, NodeDirections
using Pyrolysis.Integration: setup, PreparedProblem, _default_closure

# The closure a moving mesh takes when a solve names none, the closure it takes when
# one is named, and the refusals of `closure` and `slip` where no closure moves a node.

_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

_nodes(n, ℓ) = collect(range(0.0, ℓ; length = n + 1))
const _SIDES = (:left => 1, :right => 1)

# ============================================================================
# The problems
# ============================================================================

# Wood that chars and releases a gas.
function _wood()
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
        ρ = 150.0,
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
    return Material(name = :wood, components = (wood, char, gas), reactions = (charring,))
end

_heated() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)

# Wood on `mesh`, heated evenly on its side `heated`, every other side adiabatic, its
# temperature rising with the last coordinate.
_problem(mesh; heated = :top, tspan = (0.0, 2.0)) = PyrolysisProblem(
    mesh = mesh,
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = NamedTuple{(heated,)}((_heated(),))),
    T_initial = x -> 600.0 + 2e4 * x[end],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = tspan,
)

# An inert solid on `mesh`, heated on top.
_inert(mesh) = PyrolysisProblem(
    mesh = mesh,
    material = Material(
        name = :inert,
        components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
    ),
    bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
    T_initial = x -> 600.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 2.0),
)

_slab(nx = 4, nz = 8; options...) = box_mesh(_nodes(nx, 0.02), _nodes(nz, 0.01); options...)
_line() = uniform_mesh(0.01, 10)

# The 4 × 8 slab as a list of cells that declares no columns.
function _undeclared()
    slab = _slab()
    names = ((:left, :right), (:bottom, :top))
    return cell_mesh(
        slab.positions,
        [c.nodes for c in slab.topology.cells];
        tag = (i, k, s) -> names[k][s+1],
        pinned = (:bottom,),
    )
end

# Bends the lines of nodes inside a 2 cm × 1 cm box and leaves its sides in place.
_bend(x) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)

_hexahedra() = box_mesh(_nodes(2, 0.02), _nodes(2, 0.02), _nodes(3, 0.01))

_moving(problem; options...) = setup(problem; use_ale = true, options...).def.closure

# What tells two closures of a mesh apart: the type, the free components or the
# projectors of the nodes' free subspaces, and the cells' weights.
_free(closure) = closure.free isa NodeDirections ? closure.free.projector : closure.free
_identity(closure::PotentialClosure) =
    (typeof(closure), _free(closure), closure.cell_weight)
_same(a, b) = isequal(_identity(a), _identity(b))

# ============================================================================
# The default
# ============================================================================

const _DECLARED = (
    ("a slab", _slab(), :top),
    ("a meridian section with axial columns", _slab(coordinates = Cylindrical()), :top),
    (
        "a meridian section with radial columns",
        box_mesh(
            _nodes(8, 0.01),
            _nodes(4, 0.01);
            coordinates = Cylindrical(),
            columns = 1,
        ),
        :right,
    ),
    (
        "a sector",
        sector_mesh(0.01 .+ _nodes(4, 0.01), _nodes(4, π / 3); pinned = (:inner,)),
        :outer,
    ),
)

function _takes_the_column_closure(name, mesh, heated)
    problem = _problem(mesh; heated)
    @test mesh.topology.columns !== nothing
    @test _default_closure(mesh.topology) === :column
    default = _moving(problem)
    named = _moving(problem; closure = :column)
    @test _same(default, named)
    @test !_same(default, _moving(problem; closure = :potential))
    # Only axial columns about an axis weight the cells; the default carries the weight.
    weighted = name == "a meridian section with axial columns"
    @test (named.cell_weight isa Vector{Float64}) == weighted
    @test isequal(default.cell_weight, named.cell_weight)
end

@testset "a moving mesh of quadrilaterals that declares its columns takes the column closure when it names none: $name" for (
        name,
        mesh,
        heated,
    ) in _DECLARED

    _takes_the_column_closure(name, mesh, heated)
end

const _FREE = (
    ("a list of cells", _undeclared(), :top),
    ("an annulus", annulus_mesh(0.01 .+ _nodes(4, 0.01), 24; pinned = (:inner,)), :outer),
    ("a bent box", _slab(5, 4; transform = _bend), :top),
    ("hexahedra", _hexahedra(), :top),
)

function _takes_the_potential_closure(name, mesh, heated)
    problem = _problem(mesh; heated)
    @test _default_closure(mesh.topology) === :potential
    default = _moving(problem)
    @test _same(default, _moving(problem; closure = :potential))
    if name == "hexahedra"
        @test mesh.topology.columns !== nothing
        @test !_same(default, _moving(problem; closure = :column))
    else
        @test mesh.topology.columns === nothing
    end
end

@testset "a moving mesh without columns, and one of hexahedra, takes the potential closure when it names none: $name" for (
        name,
        mesh,
        heated,
    ) in _FREE

    _takes_the_potential_closure(name, mesh, heated)
end

function _named_closures()
    function free_components(mesh, closure)
        cl = _moving(_problem(mesh); closure)
        @test cl.free isa BitVector
        @test cl.cell_weight === nothing
        return count(cl.free), length(cl.free)
    end
    # The slab's 45 nodes have 90 components; the 5 nodes of its pinned bottom hold 10.
    slab = free_components(_slab(), :potential)
    # Of the 36 nodes of the hexahedra the 9 of the bottom are pinned; each of the
    # other 27 keeps the one component along its column.
    hexahedra = free_components(_hexahedra(), :column)
    # As on the slab, less the radial component of the 8 axis nodes above the bottom.
    section = free_components(_slab(coordinates = Cylindrical()), :potential)
    @info "free velocity components of the named closures" slab hexahedra section
    @test slab == (80, 90)
    @test hexahedra == (27, 108)
    @test section == (72, 90)
end

@testset "a named closure is the closure named" begin
    _named_closures()
end

function _line_default()
    problem = _problem(_line())
    @test _default_closure(problem.mesh.topology) === :balance
    default = _moving(problem)
    named = _moving(problem; closure = :balance)
    @test default isa BalanceRowClosure
    @test typeof(default) === typeof(named)
    for name in fieldnames(typeof(default))
        @test isequal(getfield(default, name), getfield(named, name))
    end
end

@testset "a line keeps its balance rows when it names no closure" begin
    _line_default()
end

function _solved_as_the_column_closure(nx, nz, times)
    problem = _problem(_slab(nx, nz); tspan = (first(times), last(times)))
    default = solve(problem; use_ale = true, saveat = times)
    named = solve(problem; use_ale = true, closure = :column, saveat = times)
    counts(sol) = (sol.statistics.accepted, sol.statistics.rejected)
    @info "a slab that names no closure against the column closure" nx nz default =
        counts(default) named = counts(named)
    @test default.retcode === :Success
    @test default.retcode === named.retcode
    @test counts(default) == counts(named)
    @test isequal(default.raw_solution.u[end], named.raw_solution.u[end])
end

@testset "a slab that names no closure is solved as under the column closure, in every bit" begin
    _solved_as_the_column_closure(4, 8, 0.0:1.0:2.0)
    _fast() || _solved_as_the_column_closure(20, 10, 0.0:5.0:60.0)
end

# ============================================================================
# Where no closure moves a node
# ============================================================================

_idle(name, mesh) = ArgumentError("`$name` moves no node $mesh: remove it")
const _FIXED = "on a fixed mesh (use_ale = false)"
const _PRESCRIBED = "under a prescribed mesh velocity, which gives every node's velocity"

function _refused_on_a_fixed_mesh()
    slab = _problem(_slab())
    section = _problem(_slab(coordinates = Cylindrical()))
    @test_throws _idle("closure", _FIXED) setup(slab; closure = :column)
    @test_throws _idle("closure", _FIXED) setup(slab; closure = :potential)
    @test_throws _idle("slip", _FIXED) setup(slab; slip = _SIDES)
    @test_throws _idle("closure", _FIXED) setup(section; closure = :potential)
    @test_throws _idle("closure", _FIXED) setup(_problem(_line()); closure = :balance)
end

@testset "`closure` and `slip` are refused on a fixed mesh" begin
    _refused_on_a_fixed_mesh()
end

# A slow turning of the slab about its middle.
_swirl(x, t) = 1e-4 * SVector(-(x[2] - 0.005), x[1] - 0.01) * sin(2π * t)
_prescribed(w) = (use_ale = true, correction = PrescribedCorrection(w))

function _refused_under_a_prescribed_velocity()
    slab, turning = _inert(_slab()), _prescribed(_swirl)
    @test_throws _idle("closure", _PRESCRIBED) setup(slab; turning..., closure = :column)
    @test_throws _idle("slip", _PRESCRIBED) setup(slab; turning..., slip = _SIDES)
    line, sliding = _inert(_line()), _prescribed((x, t) -> -1e-3 * x)
    @test_throws _idle("closure", _PRESCRIBED) setup(line; sliding..., closure = :balance)
end

@testset "`closure` and `slip` are refused under a prescribed mesh velocity" begin
    _refused_under_a_prescribed_velocity()
end

function _taken()
    slab, line = _problem(_slab()), _problem(_line())
    fixed = setup(slab; slip = ())
    @test fixed isa PreparedProblem
    @test fixed.def.closure === nothing
    @test _moving(_inert(_slab()); correction = PrescribedCorrection(_swirl)) isa
          BalanceRowClosure
    @test _moving(line; closure = :balance) isa BalanceRowClosure
    @test _moving(slab; closure = :potential, slip = _SIDES) isa PotentialClosure
    @test_throws ArgumentError("`slip` applies to meshes of two or three dimensions") _moving(
        line;
        slip = (:top => 1,),
    )
end

@testset "where a closure moves the nodes, `closure` and `slip` are taken" begin
    _taken()
end
