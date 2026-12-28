using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Integration: Integration, setup, integrate, least_corner_fraction
using OrdinaryDiffEq: ContinuousCallback, DiscreteCallback

# A moving mesh of more than one dimension is valid where the Jacobian of every
# live cell's map is positive at the cell's corners. The corner fraction measures
# how far a cell is from folding: its smallest corner Jacobian over their mean. A
# solve ends where a cell's fraction falls to `CORNER_FRACTION_LIMIT`, and a mesh
# with a cell at or below it at the start is refused.

_inert() = Material(
    name = :inert,
    components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2),),
)

# An inert solid at 500 K on `mesh`, adiabatic, so that only the mesh moves.
_still(mesh; t_end = 0.01) = PyrolysisProblem(
    mesh = mesh,
    material = _inert(),
    bc_set = BoundaryConditionSet(thermal = (top = AdiabaticBC(),)),
    T_initial = x -> 500.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, t_end),
)

# ============================================================================
# The corner fraction
# ============================================================================

# The unit square with its fourth corner at `(a, b)`.
_square_with(a, b) =
    (SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 1.0), SVector(a, b))

# Each cell with the Jacobians at its corners written by hand, in the corners'
# order, and the smallest over their mean.
const _CLOSED_FORMS = (
    # 1, 1, 1, 1
    ("the unit square", _square_with(1.0, 1.0), 1.0),
    # Edges (1, 0) and (0.3, 1) at every corner: 1, 1, 1, 1.
    (
        "a parallelogram",
        (SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.3, 1.0), SVector(1.3, 1.0)),
        1.0,
    ),
    # Parallel columns a unit apart, 0.3 and 1 long: at a corner the Jacobian is
    # the length of its column, 0.3, 1, 0.3, 1.
    (
        "a cell between parallel columns",
        (SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 0.3), SVector(1.0, 1.0)),
        2 * 0.3 / (0.3 + 1.0),
    ),
    # 1, 0.5, 0.5, 0: singular at the fourth corner.
    ("a cell singular at a corner", _square_with(0.5, 0.5), 0.0),
    # 1, 0.2, 0.2, −0.6, whose mean is 0.2.
    ("a folded cell", _square_with(0.2, 0.2), -3.0),
    # The one edge at both ends.
    ("a line's cell", (SVector(0.2), SVector(0.9)), 1.0),
    # Three orthogonal unit edges at each of the eight corners.
    (
        "the unit cube",
        ntuple(a -> SVector{3,Float64}((a - 1) & 1, ((a - 1) >> 1) & 1, (a - 1) >> 2), 8),
        1.0,
    ),
)

# The cell a thousand times smaller about a point as far from the origin as the
# small cell is wide, where its corners keep the relative accuracy of its edges.
function _shrunk(p::NTuple{K,SVector{D,Float64}}) where {K,D}
    about = SVector{D,Float64}(ntuple(k -> (2e-3, -1e-3, 3e-3)[k], D))
    return map(x -> about + 1e-3 * (x - about), p)
end

@testset "the corner fraction of a cell: one on a parallelogram, its sides' ratio between parallel columns, zero where it folds" begin
    largest = 0.0
    for (name, corners, fraction) in _CLOSED_FORMS, p in (corners, _shrunk(corners))
        @testset "$name" begin
            q = corner_fraction(p)
            if fraction == 0
                @test q ≈ 0 atol = 1e-14
            else
                @test q ≈ fraction rtol = 1e-14
            end
            error = abs(q - fraction) / (fraction == 0 ? 1 : abs(fraction))
            largest = max(largest, error)
        end
    end
    @info "the corner fraction's closed forms: the largest relative error" largest
end

@testset "a cell turned inside out reads a corner fraction of at least one, and an invalid corner" begin
    # The unit square with two opposite corners exchanged: −1 at every corner.
    square = _square_with(1.0, 1.0)
    turned = square[[1, 3, 2, 4]]
    @test corner_jacobians(turned) == (-1.0, -1.0, -1.0, -1.0)
    @test corner_fraction(turned) == corner_fraction(square) == 1
    @test invalid_corner(square) == 0
    @test invalid_corner(turned) == 1
    # The cell between parallel columns 0.3 and 1 long, turned likewise: −0.3 and
    # −1 at its corners, so the largest of them over their mean, 2 · 1/(0.3 + 1).
    between = (SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 0.3), SVector(1.0, 1.0))
    turned = between[[1, 3, 2, 4]]
    @test all(<(0), corner_jacobians(turned))
    @test corner_fraction(turned) ≈ 2 * 1.0 / (0.3 + 1.0) rtol = 1e-14
    @test invalid_corner(turned) == 1
end

# ============================================================================
# The start
# ============================================================================

# A 2 × 1 box of unit cells whose last line of nodes stands at `low` and `high`.
_two_cells(low, high; columns = nothing) = cell_mesh(
    [SVector(0.0, 0.0), SVector(1.0, 0.0), low, SVector(0.0, 1.0), SVector(1.0, 1.0), high],
    [(1, 2, 4, 5), (2, 3, 5, 6)];
    tag = (i, k, s) -> ((:left, :right), (:bottom, :top))[k][s+1],
    pinned = (:bottom,),
    columns,
)

const _AT_REST = PrescribedCorrection((x, t) -> SVector(0.0, 0.0))

# The corner fraction of cell 2 of `mesh`, at its node positions.
_second_cell(mesh) =
    corner_fraction(cell_corners(reduce(vcat, mesh.positions), mesh.topology, 2))

# What moves the mesh under the keywords `options`.
_motion(options) = get(options, :closure, "a prescribed mesh velocity")

# `mesh`, whose cell 2 has the corner fraction 0.04, is refused under the motion
# `options`.
function _refused(mesh; options...)
    q = _second_cell(mesh)
    @test q ≈ 0.04 rtol = 1e-12
    cp = setup(_still(mesh); use_ale = true, options...)
    message = try
        integrate(cp)
        "started"
    catch err
        err isa ArgumentError || rethrow()
        err.msg
    end
    @info "a start with a cell at the corner fraction $q" motion = _motion(options) message
    @test message ==
          "cell 2 starts about to fold: the Jacobian of its map at a corner is $q of " *
          "its mean over the corners, not more than 0.05"
end

# `mesh`, whose cell 2 has the corner fraction 0.06, starts and runs to its end.
function _starts(mesh; options...)
    q = _second_cell(mesh)
    @test q ≈ 0.06 rtol = 1e-12
    sol = integrate(setup(_still(mesh); use_ale = true, options...))
    @info "a start with a cell at the corner fraction $q" motion = _motion(options) sol.retcode
    @test sol.retcode === :Success
    @test sol.outcome === :none
end

@testset "a moving mesh that starts with a cell about to fold is refused" begin
    @testset "a corner near its cell's diagonal, a prescribed mesh velocity" begin
        # Cell 2 is the unit square with its fourth corner at (s, s): its corner
        # Jacobians are 1, s, s and 2s − 1, its fraction (2s − 1)/s.
        moved(s) = _two_cells(SVector(2.0, 0.0), SVector(1.0 + s, s))
        _refused(moved(1 / 1.96); correction = _AT_REST)
        _starts(moved(1 / 1.94); correction = _AT_REST)
        # A mesh that does not move has no such limit.
        for s in (1 / 1.96, 1 / 1.94)
            sol = integrate(setup(_still(moved(s)); use_ale = false))
            @test sol.retcode === :Success
            @test sol.outcome === :none
        end
    end
    # The last column shortened to `h`: cell 2 stands between columns 1 and h long,
    # its fraction 2h/(1 + h).
    shortened(h) = _two_cells(SVector(2.0, 0.0), SVector(2.0, h); columns = 2)
    @testset "a short column, $name" for (name, motion) in (
        ("the column closure", (; closure = :column)),
        ("the potential closure", (; closure = :potential)),
        ("a prescribed mesh velocity", (; correction = _AT_REST)),
    )
        _refused(shortened(0.04 / 1.96); motion...)
        _starts(shortened(0.06 / 1.94); motion...)
    end
end

# ============================================================================
# The end of a solve
# ============================================================================

# The corner fraction of every cell of the mesh at the positions the state `u` holds.
function _fractions(u, layout, topo)
    x = [u[position_index(layout, nd, k)] for nd = 1:n_nodes(topo) for k = 1:2]
    return [corner_fraction(cell_corners(x, topo, i)) for i = 1:n_cells(topo)]
end

# A 2 × 2 box whose centre node a prescribed mesh velocity carries toward the far
# corner, across the diagonal of cell 4 between its neighbours. The solve ends
# before the node reaches the diagonal, where the cell's fraction is at the limit.
function _box_about_to_fold(energy)
    centre(x, t) = 16x[1] * (1 - x[1]) * x[2] * (1 - x[2]) * SVector(1.0, 1.0)
    cp = setup(
        _still(box_mesh([0.0, 0.5, 1.0], [0.0, 0.5, 1.0]); t_end = 1.0);
        energy_state = energy,
        use_ale = true,
        correction = PrescribedCorrection(centre),
    )
    layout, topo = cp.def.layout, cp.def.setup.topology
    # Every accepted state: its time, its cells' fractions and the least one read.
    steps = @NamedTuple{t::Float64, all::Vector{Float64}, least::Tuple{Float64,Int}}[]
    recorder = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> begin
            u = integrator.u
            all = _fractions(u, layout, topo)
            push!(
                steps,
                (; integrator.t, all, least = least_corner_fraction(u, layout, topo)),
            )
        end;
        save_positions = (false, false),
    )
    sol = @test_logs (
        :warn,
        r"solve\(\): the solve ends at t = .*, where cell 4 is about to fold: the Jacobian of its map at a corner is 0\.0[45].* of its mean over the corners \(:invalid_cell\)",
    ) match_mode = :any integrate(cp; callback = recorder)
    @test sol.retcode === :Terminated
    @test sol.outcome === :invalid_cell
    @test sol.t[end] < 1.0
    # The last state is at the limit, in cell 4.
    q, cell = least_corner_fraction(sol.raw_solution.u[end], layout, topo)
    @test cell == 4
    @test abs(q - 0.05) <= 1e-10
    # Every accepted state before it is above the limit.
    @test length(steps) == sol.statistics.accepted
    @test steps[end].t == sol.t[end]
    @test count(step -> !(minimum(step.all) > 0.05), steps[1:(end-1)]) == 0
    # The cell named is the one of the smallest fraction.
    last_fractions = _fractions(sol.raw_solution.u[end], layout, topo)
    @test (q, cell) == findmin(last_fractions)
    @test count(step -> step.least != findmin(step.all), steps) == 0
    @info "a box about to fold, $energy form" t = sol.t[end] q - 0.05 cell sol.statistics.accepted sol.statistics.rejected
end

@testset "a solve ends where a cell comes within the limit of folding: $(energy) form" for energy in
                                                                                           (
    :temperature,
    :enthalpy,
)
    _box_about_to_fold(energy)
end

# ============================================================================
# Where the stop is built
# ============================================================================

# The validity margins of the solve on `mesh` and the callbacks that end it there.
function _validity_stop(mesh; options...)
    cp = setup(_still(mesh); options...)
    layout, topo = cp.def.layout, cp.def.setup.topology
    return Integration._folding_margins(layout, topo),
    Integration._folding_termination(layout, topo, Ref(:none))
end

@testset "the validity stop is built on a moving mesh of more than one dimension alone" begin
    two = [0.0, 0.005, 0.01]
    line = uniform_mesh(0.01, 4)
    box = box_mesh(two, two)
    meridian = box_mesh(two, two; coordinates = Cylindrical())
    hexahedra = box_mesh(two, two, [0.0, 0.003, 0.006, 0.01])
    at_rest = PrescribedCorrection((x, t) -> zero(x))
    @testset "none on $name" for (name, mesh, options) in (
        ("a moving line", line, (; use_ale = true)),
        ("a fixed box", box, (; use_ale = false)),
        ("a fixed meridian section", meridian, (; use_ale = false)),
    )
        margins, callbacks = _validity_stop(mesh; options...)
        @test margins === ()
        @test callbacks === ()
    end
    @testset "one on $name" for (name, mesh) in (
        ("a moving box", box),
        ("a moving meridian section", meridian),
        ("moving hexahedra", hexahedra),
    )
        margins, callbacks = _validity_stop(mesh; use_ale = true, correction = at_rest)
        @test length(margins) == 1
        @test length(callbacks) == 1
        @test only(callbacks) isa ContinuousCallback
    end
end
