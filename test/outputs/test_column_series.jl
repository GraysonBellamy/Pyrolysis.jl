using Test
using LinearAlgebra
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Integration
using Pyrolysis.Outputs
using Pyrolysis.States
using Pyrolysis.States: derive!, is_moving
using Pyrolysis.Closures: nodes_at_rest
using Pyrolysis.Integration:
    setup, least_corner_fraction, _column_ends, _line_length, _reference_rows
using Pyrolysis.Outputs: _snapshot_state
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian: jacobian!, jac_prototype

include(joinpath(@__DIR__, "..", "..", "examples", "douglas_fir_deck.jl"))

# What a solution reports of a mesh that moves: its columns, their mean thickness, the
# rows' tilt and alternation and the smallest corner fraction. In four parts: the series
# against values worked out by hand and against what the solve's stops read; what a line,
# a fixed mesh and a mesh without columns report; the series under the free closure and on
# other shapes of mesh; and states and failures placed by hand.

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# What a solution reports of the shape of a mesh that moves along its columns: the lines
# of nodes and their thicknesses (`columns`), their mean (`extras.thickness_history`), the
# tilt of the rows, their alternation from one column to the next and the smallest corner
# fraction (`extras.row_tilt`, `extras.row_alternation`, `extras.corner_fraction`). Every
# series is held to a value worked out by hand from the node positions of the snapshot at
# the same time, and, on the state kept there, to what the solve's stops read.

# ============================================================================
# The sections
# ============================================================================

# A wood that leaves a quarter of its mass as a char of less volume, so that the mesh
# shrinks where it chars.
_series_wood() = Material(
    name = :wood,
    components = (
        SolidComponent(
            :wood,
            ρ_intrinsic = 1500.0,
            λ = 0.0,
            ρ = 500.0,
            c = 1500.0,
            k = 0.15,
            ε = 0.9,
        ),
        SolidComponent(
            :char,
            ρ_intrinsic = 1800.0,
            λ = 0.0,
            ρ = 150.0,
            c = 1100.0,
            k = 0.08,
            ε = 0.95,
        ),
        GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
    ),
    reactions = (
        Reaction(
            :pyrolysis,
            1 => (2, 3);
            A = 1e10,
            E = 1.5e5,
            h = -3e5,
            yields = (0.25, 0.75),
        ),
    ),
)

_series_heated(q) =
    RadiativeFluxBC(q) + RadiativeBC(T_inf = 300.0) + ConvectiveBC(h = 10.0, T_inf = 300.0)

_series_problem(mesh, thermal, T_initial) = PyrolysisProblem(
    mesh = mesh,
    material = _series_wood(),
    bc_set = BoundaryConditionSet(thermal = thermal),
    T_initial = T_initial,
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 60.0),
    output_times = collect(0.0:5.0:60.0),
)

# A slab 2 cm wide and 1 cm deep, its columns across its depth, the left half of its top
# heated: that half alone chars and shrinks, and the rows tilt at its edge.
_series_slab() = _series_problem(
    box_mesh(range(0.0, 0.02; length = 21), range(0.0, 0.01; length = 11)),
    (top = _series_heated(AtFace((x, t) -> x[1] < 0.01 ? 8e4 : 0.0)),),
    x -> 450.0,
)

# A cylinder of 2 cm radius and 1 cm height, its columns along its axis, heated on its top
# and on its side.
_series_axial() = _series_problem(
    box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 9);
        coordinates = Cylindrical(),
    ),
    (top = _series_heated(5e4), right = RadiativeFluxBC(2e4) + RadiativeBC(T_inf = 300.0)),
    x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
)

# A cylinder of 1 cm radius and 1 cm height, its columns along its radius from the axis,
# heated evenly on its side, so that every one of them shrinks alike.
_series_radial() = _series_problem(
    box_mesh(
        range(0.0, 0.01; length = 9),
        range(0.0, 0.01; length = 5);
        coordinates = Cylindrical(),
        columns = 1,
    ),
    (right = _series_heated(5e4),),
    x -> 600.0 + 2e4 * x[1],
)

# Per section: its problem and the coordinate its columns run along.
const _series_sections = (
    slab = (; problem = _series_slab, along = 2),
    axial = (; problem = _series_axial, along = 2),
    radial = (; problem = _series_radial, along = 1),
)

# The sections and energy forms each testset reads.
const _series_runs =
    _fast() ? ((:slab, :temperature), (:axial, :temperature)) :
    Tuple(
        (name, energy) for energy in (:temperature, :enthalpy) for
        name in keys(_series_sections)
    )

# Every section is solved once in each form, and every testset reads that solution.
const _series_solved = Dict{Tuple{Symbol,Symbol},Any}()
const _series_moving = (; use_ale = true, closure = :column)
_series_solution(name, energy) = get!(_series_solved, (name, energy)) do
    solve(_series_sections[name].problem(); energy_state = energy, _series_moving...)
end

# ============================================================================
# The shape of a section by hand, from its node positions
# ============================================================================

# The nodes of the box `mesh` as `grid[i, j]`: `j` counts along the columns, which run
# along the coordinate `along`, and `i` across them, both by the reference coordinates.
function _series_grid(mesh, along)
    across = 3 - along
    levels(k) = sort!(unique(x[k] for x in mesh.positions))
    place = Dict((x[across], x[along]) => n for (n, x) in enumerate(mesh.positions))
    return [place[(a, b)] for a in levels(across), b in levels(along)]
end

_series_cross(a, b) = a[1] * b[2] - a[2] * b[1]

# The largest angle between an edge from one column to the next at the positions `x` and
# the same edge at `x₀`.
function _series_tilt(grid, x₀, x)
    pairs = zip(view(grid, 1:(size(grid, 1)-1), :), view(grid, 2:size(grid, 1), :))
    return maximum(pairs) do (a, b)
        e₀, e = x₀[b] - x₀[a], x[b] - x[a]
        atan(abs(_series_cross(e₀, e)), dot(e₀, e))
    end
end

# How far the rows of nodes alternate: along each row the slope of every edge and its
# change at every node between two of them; the largest, over the edges at whose two ends
# the slope changes by opposite signs, of half the smaller change.
function _series_alternation(grid, x, along)
    largest = 0.0
    for row in eachcol(grid)
        edges = [x[b] - x[a] for (a, b) in zip(row[1:(end-1)], row[2:end])]
        changes = diff([e[along] / e[3-along] for e in edges])
        for (at_first, at_last) in zip(changes[1:(end-1)], changes[2:end])
            at_first * at_last < 0 || continue
            largest = max(largest, min(abs(at_first), abs(at_last)) / 2)
        end
    end
    return largest
end

# The smallest of the Jacobians of a quadrilateral's map at its four corners over their
# mean, the corners `p` in tensor order.
function _series_corner_fraction(p)
    J = (
        _series_cross(p[2] - p[1], p[3] - p[1]),
        _series_cross(p[2] - p[1], p[4] - p[2]),
        _series_cross(p[4] - p[3], p[3] - p[1]),
        _series_cross(p[4] - p[3], p[4] - p[2]),
    )
    return minimum(J) / (sum(J) / 4)
end

# The area of a quadrilateral and its centroid by the shoelace formula, its corners `p` in
# tensor order.
function _series_area_and_centroid(p)
    around = (p[1], p[2], p[4], p[3])
    A, c = 0.0, SVector(0.0, 0.0)
    for (a, b) in zip(around, (around[2], around[3], around[4], around[1]))
        w = _series_cross(a, b)
        A += w
        c += w * (a + b)
    end
    return A / 2, c / 3A
end

# The mean thickness at the positions `x`: the slab's area over its base of 2 cm; the
# volume of revolution per radian, each cell's area times the radius of its centroid, over
# the base's, `R²/2`; and where the columns start from the axis, whose faces have no area,
# the mean of their lengths with the two at its ends counted by half.
function _series_mean_thickness(name, mesh, grid, x)
    if name === :radial
        lengths = [norm(x[line[end]] - x[line[1]]) for line in eachrow(grid)]
        ends = lengths[1] + lengths[end]
        return (sum(lengths) - ends / 2) / (length(lengths) - 1)
    end
    cells =
        [_series_area_and_centroid(map(n -> x[n], c.nodes)) for c in mesh.topology.cells]
    name === :slab && return sum(first, cells) / 0.02
    return sum(A * c[1] for (A, c) in cells) / (0.02^2 / 2)
end

# ============================================================================
# The series against the values by hand
# ============================================================================

# One row of `columns` per line of nodes, in the order of `node_lines`: its node at rest,
# which the closure holds where the columns start, and at every output time the distance
# between its two ends. The column closure moves no node off its column, so the chord
# along the column is that distance.
function _series_columns(name, energy)
    sol = _series_solution(name, energy)
    @test sol.retcode === :Success
    @test sol.t == snapshot_times(sol) == 0.0:5.0:60.0
    mesh = sol.problem.mesh
    at_rest = nodes_at_rest(sol.definition.closure, mesh.topology)
    (; lines) = node_lines(mesh.topology, mesh.positions; at_rest)
    (; base, thickness) = sol.columns
    @test size(base) == (length(lines), 2)
    @test size(thickness) == (length(lines), length(sol.t))
    @test all(base[l, :] == mesh.positions[line[1]] for (l, line) in enumerate(lines))
    @test all(iszero, base[:, _series_sections[name].along])
    for k in eachindex(sol.t)
        x = snapshot(sol, k).x
        @test maximum(enumerate(lines)) do (l, line)
            distance = norm(x[line[end]] - x[line[1]])
            abs(thickness[l, k] - distance) / distance
        end <= 1e-14
    end
    return nothing
end

@testset "the columns of a moving mesh, each line's node at rest and its length between its ends: $name, $energy form" for (
        name,
        energy,
    ) in _series_runs

    _series_columns(name, energy)
end

# The angles are those of the edges themselves, not of the faces' normals.
function _series_row_tilt(name, energy)
    sol = _series_solution(name, energy)
    mesh = sol.problem.mesh
    grid = _series_grid(mesh, _series_sections[name].along)
    for k in eachindex(sol.t)
        θ = _series_tilt(grid, mesh.positions, snapshot(sol, k).x)
        @test abs(sol.extras.row_tilt[k] - θ) <= 1e-12 * max(θ, 1e-3)
    end
    return nothing
end

@testset "the row tilt of a moving mesh against the angles of its edges across the columns: $name, $energy form" for (
        name,
        energy,
    ) in _series_runs

    _series_row_tilt(name, energy)
end

# Every cell lives, so the smallest fraction is that over all of them.
function _series_corners(name, energy)
    sol = _series_solution(name, energy)
    cells = sol.problem.mesh.topology.cells
    for k in eachindex(sol.t)
        x = snapshot(sol, k).x
        least = minimum(c -> _series_corner_fraction(map(n -> x[n], c.nodes)), cells)
        @test abs(sol.extras.corner_fraction[k] - least) <= 1e-12 * least
    end
    return nothing
end

@testset "the corner fraction of a moving mesh against its cells' corners: $name, $energy form" for (
        name,
        energy,
    ) in _series_runs

    _series_corners(name, energy)
end

# Every line keeps to its column under the column closure, so the mean of their
# thicknesses by the base each stands on is the body's volume over its base; on the axis,
# a base of no area, each of its faces counts the lines at its two ends alike.
function _series_mean(name, energy)
    sol = _series_solution(name, energy)
    mesh = sol.problem.mesh
    grid = _series_grid(mesh, _series_sections[name].along)
    for k in eachindex(sol.t)
        h = _series_mean_thickness(name, mesh, grid, snapshot(sol, k).x)
        @test abs(sol.extras.thickness_history[k] - h) <= 1e-12 * h
    end
    return nothing
end

@testset "the mean thickness of a moving mesh under the column closure is its volume over its base: $name, $energy form" for (
        name,
        energy,
    ) in _series_runs

    _series_mean(name, energy)
end

# The slopes are those of the edges themselves, not of the faces' normals.
function _series_row_alternation(name, energy)
    sol = _series_solution(name, energy)
    (; along) = _series_sections[name]
    grid = _series_grid(sol.problem.mesh, along)
    for k in eachindex(sol.t)
        a = _series_alternation(grid, snapshot(sol, k).x, along)
        @test abs(sol.extras.row_alternation[k] - a) <= 1e-12
    end
    return nothing
end

@testset "the row alternation of a moving mesh against the slopes of its rows: $name, $energy form" for (
        name,
        energy,
    ) in _series_runs

    _series_row_alternation(name, energy)
end

# ============================================================================
# The series against what the stops read
# ============================================================================

# On the state kept at every output time, the thickness of each line is the length the
# thickness stop reads, the corner fraction the one the solve ends on where a cell folds,
# and the alternation the one that ends a solve of gas transport, all to the last bit.
function _series_stops(name, energy)
    sol = _series_solution(name, energy)
    cp = setup(sol.problem; energy_state = energy, _series_moving...)
    (; layout) = cp.def
    topo = cp.def.setup.topology
    ends = only(_column_ends(cp, topo))
    rows = _reference_rows(topo, cp.def.setup.reference)
    @test length(ends.nodes) == size(sol.columns.thickness, 1)
    for k in eachindex(sol.t)
        u = _snapshot_state(sol.snapshots, k)
        lengths = [_line_length(u, layout, ends, l) for l in eachindex(ends.nodes)]
        @test sol.columns.thickness[:, k] == lengths
        @test sol.extras.corner_fraction[k] == least_corner_fraction(u, layout, topo)[1]
        ds = derive!(cp.ws.derived, u, layout, cp.def.setup)
        @test sol.extras.row_alternation[k] ==
              row_alternation(rows, ds.geometry.face_normal).largest
    end
    return nothing
end

@testset "the series of a moving mesh read what the solve's stops read: $name, $energy form" for (
        name,
        energy,
    ) in _series_runs

    _series_stops(name, energy)
end

# What a solution reports of its mesh's motion where the mesh is not a section moving
# along its columns: the empty columns and the `NaN` series of a line, of a fixed mesh
# and of a moving mesh that declares no columns, whose corner fraction alone is a
# number; the mean thickness of a slab heated evenly, which is its line's; and the
# residual and the Jacobian of a moving section, whose allocations stay zero, the
# series being written from the observer's own state.

const _plain_forms = _fast() ? (:temperature,) : (:temperature, :enthalpy)

# A wood that chars to a quarter of its mass and shrinks as it does, its gas leaving
# the cell that makes it.
_plain_wood() = Material(
    name = :wood,
    components = (
        SolidComponent(
            :wood,
            ρ_intrinsic = 1500.0,
            λ = 0.0,
            ρ = 500.0,
            c = 1500.0,
            k = 0.15,
            ε = 0.9,
        ),
        SolidComponent(
            :char,
            ρ_intrinsic = 1800.0,
            λ = 0.0,
            ρ = 150.0,
            c = 1100.0,
            k = 0.08,
            ε = 0.95,
        ),
        GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
    ),
    reactions = (
        Reaction(
            :pyrolysis,
            1 => (2, 3);
            A = 1e10,
            E = 1.5e5,
            h = -3e5,
            yields = (0.25, 0.75),
        ),
    ),
)

# The wood on `mesh`, heated evenly on the tag `heated` and adiabatic on the others,
# its temperature rising by 200 K over the centimetre along the last axis from 600 K.
_plain_problem(mesh; heated = :top, along = lastindex(first(mesh.positions)), tspan) =
    PyrolysisProblem(
        mesh = mesh,
        material = _plain_wood(),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{(heated,)}((
                RadiativeFluxBC(5e4) +
                RadiativeBC(T_inf = 300.0) +
                ConvectiveBC(h = 10.0, T_inf = 300.0),
            )),
        ),
        T_initial = x -> 600.0 + 2e4 * x[along],
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = tspan,
    )

# The slab 2 cm wide and 1 cm deep of `nx × nz` cells, and the line of its depth.
_plain_slab(nx, nz; transform = identity, tspan = (0.0, 60.0)) = _plain_problem(
    box_mesh(
        range(0.0, 0.02; length = nx + 1),
        range(0.0, 0.01; length = nz + 1);
        transform,
    );
    tspan,
)
_plain_line(n) = _plain_problem(uniform_mesh(0.01, n); tspan = (0.0, 60.0))

const _plain_times = collect(0.0:5.0:60.0)

# The line of ten cells moving over a minute, solved once in each energy form.
const _plain_line_solutions = Dict{Symbol,Any}()
_plain_line_solution(form) = get!(_plain_line_solutions, form) do
    solve(
        _plain_line(10);
        use_ale = true,
        energy_state = form,
        reltol = 1e-6,
        saveat = _plain_times,
    )
end

# A solution that ran to its end and reports no line of nodes along a column, and no
# tilt and no alternation of rows, at any of its times.
function _plain_reports_no_columns(sol)
    @test sol.retcode === :Success
    @test sol.outcome === :none
    @test size(sol.columns.base) == (0, 0)
    @test size(sol.columns.thickness) == (0, length(sol.t))
    @test length(sol.extras.row_tilt) == length(sol.t)
    @test all(isnan, sol.extras.row_tilt)
    @test length(sol.extras.row_alternation) == length(sol.t)
    @test all(isnan, sol.extras.row_alternation)
    @test length(sol.extras.corner_fraction) == length(sol.t)
    @test length(sol.extras.thickness_history) == length(sol.t)
    return nothing
end

# ============================================================================
# A line
# ============================================================================

# A line's cells hold no corner to fold about and its thickness is its own: the distance
# from its first node to its last, every cell of it live.
function _plain_line_reports_its_thickness_alone(sol)
    _plain_reports_no_columns(sol)
    @test all(isnan, sol.extras.corner_fraction)
    @test all(isfinite, sol.z)
    @test sol.extras.thickness_history == sol.z[end, :] .- sol.z[1, :]
    @test last(sol.extras.thickness_history) < first(sol.extras.thickness_history)
    return nothing
end

@testset "a line reports no columns, no tilt, no alternation and no corner fraction: $form form" for form in
                                                                                                     _plain_forms

    _plain_line_reports_its_thickness_alone(_plain_line_solution(form))
end

function _plain_douglas_fir_line_reports()
    sol = solve(douglas_fir_line(20; t_end = 60.0); DOUGLAS_FIR_SOLVE..., use_ale = true)
    _plain_line_reports_its_thickness_alone(sol)
    @test first(sol.extras.thickness_history) == DOUGLAS_FIR_THICKNESS
    return nothing
end

if !_fast()
    @testset "the Douglas fir line moving reports no columns, no tilt, no alternation and no corner fraction" begin
        _plain_douglas_fir_line_reports()
    end
end

# ============================================================================
# A fixed mesh
# ============================================================================

# The mesh declares its columns, which no node moves along.
function _plain_fixed_slab_reports_nothing(nx, nz, form)
    problem = _plain_slab(nx, nz)
    @test problem.mesh.topology.columns == 2
    sol = solve(problem; energy_state = form, saveat = _plain_times)
    @test !is_moving(sol.definition.layout)
    _plain_reports_no_columns(sol)
    @test all(isnan, sol.extras.corner_fraction)
    @test all(isnan, sol.extras.thickness_history)
    return nothing
end

@testset "a fixed mesh reports no columns, no tilt, no alternation, no corner fraction and no mean thickness: $form form" for form in
                                                                                                                              _plain_forms

    _plain_fixed_slab_reports_nothing((_fast() ? (4, 8) : (20, 10))..., form)
end

# ============================================================================
# A moving mesh that declares no columns
# ============================================================================

# The slab's nodes displaced inside it and left in place on its sides: the lines of nodes
# between them bend, so the mesh declares no columns.
_plain_bent(x) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)

# Twice the signed area of the triangle `a`, `b`, `c`.
_plain_twice_area(a, b, c) = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])

# The corner fraction of a quadrilateral with the corners `p` (the second beside the
# first along the first axis, the third along the second): the determinant of its map at
# a corner is twice the area of the triangle that corner makes with the two beside it,
# and the mean of the four is the cell's area.
function _plain_corner_fraction(p)
    corners = (
        _plain_twice_area(p[1], p[2], p[3]),
        _plain_twice_area(p[2], p[4], p[1]),
        _plain_twice_area(p[3], p[1], p[4]),
        _plain_twice_area(p[4], p[3], p[2]),
    )
    area = (_plain_twice_area(p[1], p[2], p[4]) + _plain_twice_area(p[1], p[4], p[3])) / 2
    return minimum(corners) / area
end

# The least corner fraction of the live cells of the snapshot `s`.
_plain_least_corner_fraction(s, topology) = minimum(
    _plain_corner_fraction(map(node -> s.x[node], cell.nodes)) for
    (cell, live) in zip(topology.cells, s.active) if live
)

function _plain_bent_slab_solution(form)
    return solve(
        _plain_slab(4, 8; transform = _plain_bent, tspan = (0.0, 20.0));
        use_ale = true,
        closure = :potential,
        slip = (:left => 1, :right => 1),
        energy_state = form,
        saveat = [0.0, 10.0, 20.0],
    )
end

function _plain_bent_slab_reports_its_corner_fraction_alone(form)
    sol = _plain_bent_slab_solution(form)
    topology = sol.problem.mesh.topology
    @test topology.columns === nothing
    @test is_moving(sol.definition.layout)
    _plain_reports_no_columns(sol)
    @test all(isnan, sol.extras.thickness_history)
    @test length(sol.t) == 3
    by_hand =
        [_plain_least_corner_fraction(snapshot(sol, k), topology) for k in eachindex(sol.t)]
    # The cells deform, so each time holds a value of its own.
    @test allunique(by_hand)
    @test all(abs.(sol.extras.corner_fraction .- by_hand) .<= 1e-12 .* by_hand)
    return nothing
end

@testset "a moving mesh without columns reports its corner fraction alone: $form form" for form in
                                                                                           _plain_forms

    _plain_bent_slab_reports_its_corner_fraction_alone(form)
end

# ============================================================================
# The slab heated evenly and its line
# ============================================================================

# The slab moving along its columns, heated alike over its top, is the line of its depth
# beside itself: the mean of its columns' thicknesses is the line's thickness at every
# output time.
function _plain_even_slab_solution(form)
    return solve(
        _plain_slab(20, 10);
        use_ale = true,
        closure = :column,
        energy_state = form,
        reltol = 1e-6,
        saveat = _plain_times,
    )
end

function _plain_even_slab_keeps_its_lines_thickness(form)
    slab = _plain_even_slab_solution(form)
    line = _plain_line_solution(form)
    @test slab.retcode === :Success
    @test slab.outcome === :none
    @test slab.t == line.t == _plain_times
    @test maximum(abs.(slab.extras.thickness_history .- line.extras.thickness_history)) <=
          1e-9
    return nothing
end

if !_fast()
    @testset "a slab heated evenly keeps its line's thickness: $form form" for form in
                                                                               _plain_forms

        _plain_even_slab_keeps_its_lines_thickness(form)
    end
end

# ============================================================================
# Allocations
# ============================================================================

# The cylinder of 1 cm radius whose columns run along the radius from its axis, heated on
# its side.
_plain_radial_section() = _plain_problem(
    box_mesh(
        range(0.0, 0.01; length = 9),
        range(0.0, 0.01; length = 5);
        coordinates = Cylindrical(),
        columns = 1,
    );
    heated = :right,
    along = 1,
    tspan = (0.0, 2.0),
)

const _plain_sections = (
    ("a slab", () -> _plain_slab(20, 10)),
    ("a meridian section with radial columns", _plain_radial_section),
)

# The bytes of one residual and of one Jacobian after a first call of each, measured
# inside a function.
function _plain_allocations(cp)
    u = copy(cp.u0)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 0.0, cp.ws)
    r = @allocated residual!(du, u, cp.def, 0.0, cp.ws)
    jacobian!(J, cp.jacobian, u, 0.0)
    j = @allocated jacobian!(J, cp.jacobian, u, 0.0)
    return r, j
end

function _plain_section_allocates_nothing(build, form)
    cp = setup(build(); use_ale = true, closure = :column, energy_state = form)
    @test is_moving(cp.def.layout)
    @test cp.def.setup.topology.columns !== nothing
    r, j = _plain_allocations(cp)
    @test r == 0
    @test j == 0
    return nothing
end

@testset "the series of a moving mesh add no allocation to the residual and the Jacobian: $section, $form form" for (
        section,
        build,
    ) in _plain_sections,
    form in (:temperature, :enthalpy)

    _plain_section_allocates_nothing(build, form)
end

# The series a solution of a moving mesh reports of the mesh's shape, on meshes whose
# columns are not the upright ones of a slab held at its bottom: a slab under the free
# closure, whose lines of nodes lean and bend; a slab held at its top; the rays of a
# cylinder and of a sector, of unequal length; the columns of a box of hexahedra. Each
# series is held to the node positions of the snapshots and the numbering of the mesh's
# nodes, on two states of each deck, the second with its nodes placed by hand, and in the
# full tier on its solves over 60 s in both energy forms.

# ============================================================================
# The decks
# ============================================================================

_shapes_wood() = Material(
    name = :wood,
    components = (
        SolidComponent(
            :wood,
            ρ_intrinsic = 1500.0,
            λ = 0.0,
            ρ = 500.0,
            c = 1500.0,
            k = 0.15,
            ε = 0.9,
        ),
        SolidComponent(
            :char,
            ρ_intrinsic = 1800.0,
            λ = 0.0,
            ρ = 150.0,
            c = 1100.0,
            k = 0.08,
            ε = 0.95,
        ),
        GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
    ),
    reactions = (
        Reaction(
            :pyrolysis,
            1 => (2, 3);
            A = 1e10,
            E = 1.5e5,
            h = -3e5,
            yields = (0.25, 0.75),
        ),
    ),
)

# A side under the flux `q` that loses heat to 300 K.
_shapes_heated(q) =
    RadiativeFluxBC(q) + RadiativeBC(T_inf = 300.0) + ConvectiveBC(h = 10.0, T_inf = 300.0)

_shapes_problem(mesh, T, thermal; symmetry = ()) = PyrolysisProblem(
    mesh = mesh,
    material = _shapes_wood(),
    bc_set = BoundaryConditionSet(; thermal, symmetry),
    T_initial = T,
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 60.0),
)

_shapes_nodes(n, ℓ) = range(0.0, ℓ; length = n + 1)

const _shapes_width, _shapes_height = 0.02, 0.01

# The slab of 20 × 10 cells from 450 K, the left half of its side `heated` under
# 8e4 W/m², held on the side `held`.
function _shapes_slab(; heated, held)
    mesh = box_mesh(
        _shapes_nodes(20, _shapes_width),
        _shapes_nodes(10, _shapes_height);
        pinned = (held,),
    )
    side = _shapes_heated(AtFace((x, t) -> x[1] < _shapes_width / 2 ? 8e4 : 0.0))
    return _shapes_problem(mesh, x -> 450.0, NamedTuple{(heated,)}((side,)))
end

# The cylinder of 8 × 4 cells whose columns run along the radius from the axis, the upper
# half of its side heated.
function _shapes_cylinder()
    mesh = box_mesh(
        _shapes_nodes(8, 0.01),
        _shapes_nodes(4, 0.01);
        coordinates = Cylindrical(),
        columns = 1,
    )
    side = _shapes_heated(AtFace((x, t) -> x[2] > 0.005 ? 5e4 : 0.0))
    return _shapes_problem(mesh, x -> 600.0 + 2e4 * x[1], (right = side,))
end

# The box of 2 × 2 × 3 hexahedra heated on its top.
function _shapes_box()
    mesh = box_mesh(_shapes_nodes(2, 0.02), _shapes_nodes(2, 0.02), _shapes_nodes(3, 0.01))
    return _shapes_problem(mesh, x -> 600.0 + 2e4 * x[3], (top = _shapes_heated(5e4),))
end

# The sector of 60° held on its inner circle between two symmetry planes: 4 rings of 4
# cells, which span 6°, 12°, 18° and 24°, so that the part of the inner circle a ray
# stands on is not half of the chords beside it.
function _shapes_sector()
    θ = π / 3 .* [0.0, 0.1, 0.3, 0.6, 1.0]
    mesh = sector_mesh(range(0.01, 0.02; length = 5), θ; pinned = (:inner,))
    return _shapes_problem(
        mesh,
        x -> 600.0 + 5e3 * (x[1] + x[2]),
        (outer = _shapes_heated(5e4), inner = ConvectiveBC(h = 15.0, T_inf = 300.0));
        symmetry = (:start, :stop),
    )
end

const _shapes_free = (; closure = :potential, slip = (:left => 1, :right => 1))

_shapes_setup(problem, energy; closure...) = setup(
    problem;
    energy_state = energy,
    use_ale = true,
    time_scale = problem.dt_initial,
    closure...,
)

# The solution of the prepared problem `cp` over its 60 s, at 13 output times.
function _shapes_solved(cp)
    sol = integrate(cp; saveat = collect(0.0:5.0:60.0))
    @test succeeded(sol)
    @test sol.t == 0.0:5.0:60.0
    return sol
end

# A solution of `cp` that holds two states, its start and the start with every node moved
# from its reference position `x` to `motion(x)`.
function _shapes_placed(cp, motion)
    layout = cp.def.layout
    moved = copy(cp.u0)
    for (nd, x) in enumerate(cp.problem.mesh.positions), (k, xₖ) in enumerate(motion(x))
        moved[position_index(layout, nd, k)] = xₖ
    end
    statistics = SolverStatistics(;
        accepted = 0,
        rejected = 0,
        rhs_evaluations = 0,
        jacobians = 0,
        linear_solves = 0,
        nonlinear_failures = 0,
        domain_rejections = 0,
        largest_constraint_residual = 0.0,
        invocations = 0,
    )
    return PyrolysisSolution(
        cp.problem,
        [0.0, 1.0],
        [cp.u0, moved],
        cp.def,
        cp.ws,
        :Success,
        0.0,
        statistics,
        nothing,
    )
end

# Runs `check(cp, sol)` on a solution of `problem` whose second state has its nodes where
# `motion` puts them, and in the full tier on its solves. Returns the first of them.
function _shapes_each(check, problem, motion; closure...)
    cp = _shapes_setup(problem, :temperature; closure...)
    placed = _shapes_placed(cp, motion)
    @testset "nodes placed by hand" begin
        check(cp, placed)
    end
    _fast() && return placed
    @testset "solved, $energy" for energy in (:temperature, :enthalpy)
        prepared = _shapes_setup(problem, energy; closure...)
        check(prepared, _shapes_solved(prepared))
    end
    return placed
end

# ============================================================================
# The columns by hand
# ============================================================================

# The node ids of a mesh numbered with its first axis fastest, in one column per line of
# nodes and one row per level of the line's `n` nodes, from the low end of the axis the
# lines run along: the mesh's last axis, or its first.
_shapes_along_last(topo, n) = permutedims(reshape(collect(1:n_nodes(topo)), :, n))
_shapes_along_first(topo, n) = reshape(collect(1:n_nodes(topo)), n, :)

# At every output time (a column) the distance of every line's end nodes, and the length
# of the vector between them along its direction at the start.
function _shapes_lengths(sol, lines)
    x₀ = sol.problem.mesh.positions
    ends = [(line[1], line[end]) for line in eachcol(lines)]
    pairs = [
        begin
            x = snapshot(sol, k).x
            chord, column = x[b] - x[a], x₀[b] - x₀[a]
            (norm(chord), dot(chord, column) / norm(column))
        end for (a, b) in ends, k in eachindex(sol.t)
    ]
    return (; distance = first.(pairs), along = last.(pairs))
end

# The largest relative difference of `a` from `b`.
_shapes_off(a, b) = maximum(abs.(a .- b) ./ abs.(b))

# The angle between the edge from node `a` to node `b` at the positions `x` and at `x₀`.
function _shapes_turn(x, x₀, a, b)
    e, e₀ = x[b] - x[a], x₀[b] - x₀[a]
    return atan(abs(e₀[1] * e[2] - e₀[2] * e[1]), dot(e₀, e))
end

# At every output time the largest turn of an edge between two lines of nodes, and of
# one between two nodes of a line, on a mesh of quadrilaterals.
function _shapes_turns(sol, lines)
    x₀ = sol.problem.mesh.positions
    levels, n = size(lines)
    turns = map(eachindex(sol.t)) do k
        x = snapshot(sol, k).x
        across = maximum(
            _shapes_turn(x, x₀, lines[j, l], lines[j, l+1]) for j = 1:levels, l = 1:(n-1)
        )
        along = maximum(
            _shapes_turn(x, x₀, lines[j, l], lines[j+1, l]) for j = 1:(levels-1), l = 1:n
        )
        (across, along)
    end
    return (; across = first.(turns), along = last.(turns))
end

# Half for the first and the last of `n` lines and one for every other: the parts of a
# base of alike faces.
_shapes_halves(n) = [l in (1, n) ? 0.5 : 1.0 for l = 1:n]

_shapes_mean(weight, thickness) = vec(sum(weight .* thickness; dims = 1)) ./ sum(weight)

# What the thickness stop reads of every line in every kept state.
function _shapes_stop_lengths(cp, sol)
    layout, topo = cp.def.layout, cp.def.setup.topology
    ends = only(Integration._column_ends(cp, topo))
    @test snapshot_times(sol) == sol.t
    return [
        Integration._line_length(
            Outputs._snapshot_state(sol.snapshots, k),
            layout,
            ends,
            l,
        ) for l in eachindex(ends.nodes), k in eachindex(sol.t)
    ]
end

# The columns of `sol` are the lines `lines`: based where each is held, and as long as
# the thickness stop reads them.
function _shapes_check_columns(cp, sol, lines)
    x₀ = sol.problem.mesh.positions
    @test sol.columns.base == stack(x₀[nd] for nd in lines[1, :]; dims = 1)
    @test size(sol.columns.thickness) == (size(lines, 2), length(sol.t))
    @test sol.columns.thickness == _shapes_stop_lengths(cp, sol)
    return nothing
end

# ============================================================================
# The free closure
# ============================================================================

# Under the free closure a line's far node moves across its column: every line's
# thickness is the chord between its end nodes along the column, which is shorter than
# the chord; the tilt is that of the edges between the lines; the mean thickness is the
# lines' by their parts of the base.
function _shapes_check_free_slab(cp, sol)
    lines = _shapes_along_last(cp.def.setup.topology, 11)
    _shapes_check_columns(cp, sol, lines)
    (; distance, along) = _shapes_lengths(sol, lines)
    @test _shapes_off(sol.columns.thickness, along) <= 1e-14
    @test _shapes_off(distance, along) > 1e-14
    (; across) = _shapes_turns(sol, lines)
    @test maximum(abs.(sol.extras.row_tilt .- across) ./ max.(across, 1e-3)) <= 1e-12
    mean = _shapes_mean(_shapes_halves(21), along)
    @test _shapes_off(sol.extras.thickness_history, mean) <= 1e-12
    return nothing
end

# Nodes that move across their columns by the square of their height, so that every line
# inside the slab bends, and down by far less: the edges along the columns turn more than
# every edge between them.
function _shapes_bend(x)
    bulge, z = sinpi(x[1] / _shapes_width), x[2] / _shapes_height
    return SVector(x[1] + 2e-3 * bulge * z^2, x[2] - 2e-4 * bulge * z)
end

function _shapes_leaning_columns()
    problem = _shapes_slab(heated = :top, held = :bottom)
    placed = _shapes_each(_shapes_check_free_slab, problem, _shapes_bend; _shapes_free...)
    turns = _shapes_turns(placed, _shapes_along_last(problem.mesh.topology, 11))
    @test turns.along[2] > turns.across[2] > 0
    return nothing
end

@testset "the columns of a slab the free closure moves" begin
    _shapes_leaning_columns()
end

# ============================================================================
# A mesh held at the far end of its columns
# ============================================================================

# The slab held at its top and heated over the left half of its bottom: every line starts
# at its top node.
function _shapes_check_hanging_slab(cp, sol)
    lines = _shapes_along_last(cp.def.setup.topology, 11)[end:-1:1, :]
    _shapes_check_columns(cp, sol, lines)
    @test all(>(0), sol.columns.thickness)
    @test _shapes_off(sol.columns.thickness, _shapes_lengths(sol, lines).distance) <= 1e-14
    return nothing
end

@testset "a mesh held at the far end of its columns reports them from there" begin
    problem = _shapes_slab(heated = :bottom, held = :top)
    shrink(x) = SVector(
        x[1],
        _shapes_height - (_shapes_height - x[2]) * (1 - 0.1 * x[1] / _shapes_width),
    )
    _shapes_each(_shapes_check_hanging_slab, problem, shrink; closure = :column)
end

# ============================================================================
# Rays
# ============================================================================

# The cylinder's rays start on the axis, whose faces sweep no area: its mean thickness is
# theirs by plain shares of the axis.
function _shapes_check_cylinder(cp, sol)
    lines = _shapes_along_first(cp.def.setup.topology, 9)
    _shapes_check_columns(cp, sol, lines)
    (; distance) = _shapes_lengths(sol, lines)
    @test _shapes_off(sol.columns.thickness, distance) <= 1e-14
    mean = _shapes_mean(_shapes_halves(5), distance)
    @test _shapes_off(sol.extras.thickness_history, mean) <= 1e-12
    return nothing
end

@testset "a cylinder averages its rays by plain shares of the axis" begin
    shrink(x) = SVector(x[1] * (1 - 0.1 * (x[2] / 0.01)^2), x[2])
    _shapes_each(_shapes_check_cylinder, _shapes_cylinder(), shrink; closure = :column)
end

# The parts of the sector's inner circle the rays `lines` stand on: each chord sweeps,
# per unit velocity of either of its nodes along that node's ray, half of its length
# across the ray.
function _shapes_shares(x₀, lines)
    shares = zeros(size(lines, 2))
    for l = 1:(size(lines, 2)-1)
        chord = x₀[lines[1, l+1]] - x₀[lines[1, l]]
        for m in (l, l + 1)
            ray = normalize(x₀[lines[end, m]] - x₀[lines[1, m]])
            shares[m] += abs(chord[1] * ray[2] - chord[2] * ray[1]) / 2
        end
    end
    return shares
end

function _shapes_check_sector(cp, sol)
    lines = _shapes_along_first(cp.def.setup.topology, 5)
    _shapes_check_columns(cp, sol, lines)
    (; distance) = _shapes_lengths(sol, lines)
    @test _shapes_off(sol.columns.thickness, distance) <= 1e-14
    mean = _shapes_mean(_shapes_shares(sol.problem.mesh.positions, lines), distance)
    @test _shapes_off(sol.extras.thickness_history, mean) <= 1e-12
    return nothing
end

@testset "a sector's columns run along its rays" begin
    shrink(x) = x * (1 - 0.1 * (norm(x) - 0.01) / norm(x) * atan(x[2], x[1]))
    _shapes_each(_shapes_check_sector, _shapes_sector(), shrink; closure = :column)
end

# ============================================================================
# Hexahedra
# ============================================================================

# The least Jacobian determinant of a hexahedron of corners `p`, the first axis fastest,
# at its corners over their mean: at each the triple product of the edges that meet there.
function _shapes_hexahedron_fraction(p)
    corner(i, j, k) = p[1+i+2j+4k]
    J = [
        dot(
            cross(corner(1, j, k) - corner(0, j, k), corner(i, 1, k) - corner(i, 0, k)),
            corner(i, j, 1) - corner(i, j, 0),
        ) for i = 0:1, j = 0:1, k = 0:1
    ]
    return minimum(J) / (sum(J) / 8)
end

function _shapes_volume(topo, x)
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, x), topo.cross_section, topo)
    return sum(g.cell_volume)
end

function _shapes_check_box(cp, sol)
    topo = cp.def.setup.topology
    lines = _shapes_along_last(topo, 4)
    @test size(lines, 2) == 9
    _shapes_check_columns(cp, sol, lines)
    @test _shapes_off(sol.columns.thickness, _shapes_lengths(sol, lines).distance) <= 1e-14
    positions = [snapshot(sol, k).x for k in eachindex(sol.t)]
    fraction = map(positions) do x
        minimum(_shapes_hexahedron_fraction(map(nd -> x[nd], c.nodes)) for c in topo.cells)
    end
    @test _shapes_off(sol.extras.corner_fraction, fraction) <= 1e-12
    height = [_shapes_volume(topo, x) / 0.02^2 for x in positions]
    @test _shapes_off(sol.extras.thickness_history, height) <= 1e-12
    @test all(isfinite, sol.extras.row_tilt)
    @test all(isnan, sol.extras.row_alternation)
    return nothing
end

@testset "hexahedra report their columns and their corner fraction" begin
    slip = (:left => 1, :right => 1, :front => 2, :back => 2)
    shrink(x) = SVector(x[1], x[2], x[3] * (1 - 0.1 * (x[1] / 0.02) * (x[2] / 0.02)))
    _shapes_each(_shapes_check_box, _shapes_box(), shrink; closure = :potential, slip)
end

# The series of a moving mesh whose columns are declared, at a state that holds dead
# cells and at an output time whose residual cannot be evaluated.

using Test
using Logging
using Pyrolysis
using Pyrolysis.Deactivation: element_death!
using Pyrolysis.Integration: Integration, setup
using Pyrolysis.Meshes: n_cells
using Pyrolysis.Outputs: Outputs, series_tags
using Pyrolysis.Physics: TransportFailure
using Pyrolysis.States: derive!, position_index

# ============================================================================
# The slab
# ============================================================================

const _posed_width = 0.02
const _posed_height = 0.01
const _posed_n = 4

# A wood that chars, its gas at rest.
function _posed_wood()
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
    )
    char = SolidComponent(
        :char;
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

# A slab of the wood, 2 cm × 1 cm on 4 × 4 cells whose columns stand on the bottom, hot
# enough to react, the left half of its top heated, so that its columns shrink apart. The
# flux raises a transport failure at the time `failing`, and at no other.
function _posed_slab(; failing = NaN)
    flux(x, t) =
        t == failing ? throw(TransportFailure(:unsolved, "the flux at t = $t")) :
        x[1] < _posed_width / 2 ? 8e4 : 0.0
    return PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, _posed_width; length = _posed_n + 1),
            range(0.0, _posed_height; length = _posed_n + 1),
        ),
        material = _posed_wood(),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(AtFace(flux)) + RadiativeBC(T_inf = 300.0),
                bottom = AdiabaticBC(),
                left = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
        ),
        T_initial = x -> 650.0,
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 4.0),
        output_times = collect(0.0:4.0),
    )
end

_posed_moving(problem, energy) =
    setup(problem; energy_state = energy, use_ale = true, closure = :column)

# ============================================================================
# Dead cells
# ============================================================================

# The node and the cell `a`-th from the left and `b`-th from the bottom.
_posed_node(a, b) = a + (b - 1) * (_posed_n + 1)
_posed_cell(a, b) = a + (b - 1) * _posed_n

# The heights of the slab's nodes, by column and level: every column shrunk by a factor
# of its own, and the top left corner lowered further, so that the top left cell is the
# most distorted one and its top the steepest of the faces across the columns.
function _posed_heights()
    shrunk = (0.96, 0.90, 0.98, 0.93, 1.0)
    y = [
        shrunk[a] * _posed_height * (b - 1) / _posed_n for
        a = 1:(_posed_n+1), b = 1:(_posed_n+1)
    ]
    y[1, end] = y[1, end-1] + 0.2 * _posed_height / _posed_n
    return y
end

# The state is placed by hand, since no solve holds a dead cell on such a mesh: `setup`
# refuses `deactivation` on a mesh of more than one dimension. The rows of the dead cells
# are masked as element death masks them, and the derived state reads its live cells from
# that mask.
function _posed_dead_cells()
    cp = _posed_moving(_posed_slab(), :temperature)
    layout, state_setup = cp.def.layout, cp.def.setup
    topo = state_setup.topology
    y = _posed_heights()
    u = copy(cp.u0)
    for a = 1:(_posed_n+1), b = 1:(_posed_n+1)
        u[position_index(layout, _posed_node(a, b), 2)] = y[a, b]
    end

    # A cell between two columns, its sides `h₁` and `h₂` high, has the corner fraction
    # 2 min(h₁, h₂)/(h₁ + h₂).
    fraction = zeros(n_cells(topo))
    for a = 1:_posed_n, b = 1:_posed_n
        h₁, h₂ = y[a, b+1] - y[a, b], y[a+1, b+1] - y[a+1, b]
        fraction[_posed_cell(a, b)] = 2 * min(h₁, h₂) / (h₁ + h₂)
    end
    tilt = [
        atan(abs(y[a+1, b] - y[a, b]), _posed_width / _posed_n) for
        a = 1:_posed_n, b = 1:(_posed_n+1)
    ]
    dead = _posed_cell(1, _posed_n)
    live = setdiff(1:n_cells(topo), dead)
    @test argmin(fraction) == dead
    @test minimum(fraction[live]) > 2 * fraction[dead]
    # The steepest face is the top of the dead cell, which no live cell touches.
    @test Tuple(argmax(tilt)) == (1, _posed_n + 1)
    steepest = maximum(tilt)
    @test sort(vec(tilt))[end-1] < 0.8 * steepest

    def = Outputs._observer_definition(cp.def)
    surface, back = series_tags(topo)
    ctx = Outputs._SeriesContext(def, surface, back, nothing)
    series = Outputs._Series(ctx, state_setup.material, 0, 0, 3)
    ds = cp.ws.derived
    # Entry 1 with every cell live, entry 2 with the top left one dead, entry 3 with none
    # live.
    for (k, cells) in enumerate(((), (dead,), 1:n_cells(topo)))
        element_death!(layout, topo, cells)
        derive!(ds, u, layout, state_setup)
        @test findall(!, ds.active) == collect(cells)
        Outputs._motion_series!(series, k, ds, topo, ctx.motion)
    end
    (; corner_fraction, row_tilt) = series.extras
    @test corner_fraction[1] ≈ minimum(fraction) rtol = 1e-12
    @test corner_fraction[2] ≈ minimum(fraction[live]) rtol = 1e-12
    @test corner_fraction[2] != corner_fraction[1]
    @test isnan(corner_fraction[3])
    for k = 1:3
        @test abs(row_tilt[k] - steepest) <= 1e-12 * max(steepest, 1e-3)
    end
    return nothing
end

@testset "the corner fraction reads the live cells alone and the row tilt every face" begin
    _posed_dead_cells()
end

# ============================================================================
# An output whose residual cannot be evaluated
# ============================================================================

# The slab solved with its outputs recorded along the solve (`observed`) or reconstructed
# from the states it saves, its flux failing at the output time 1 s, which no evaluation
# of the solve itself reads: the columns' thicknesses are unknown there alone, and their
# base, which depends on no time, is that of the solve whose flux never fails.
function _posed_unknown_output(energy)
    clean = _posed_moving(_posed_slab(), energy)
    failing = _posed_moving(_posed_slab(failing = 1.0), energy)
    @testset "$(observed ? "recorded along the solve" : "from the saved states")" for observed in
                                                                                      (
        true,
        false,
    )
        plain =
            @test_logs min_level = Logging.Warn Integration._integrate(clean, Val(observed))
        sol = @test_logs(
            (:warn, r"the outputs at t = 1\.0 are unknown: .* gas transport unsolved: "),
            min_level = Logging.Warn,
            Integration._integrate(failing, Val(observed)),
        )
        @test plain.retcode === sol.retcode === :Success
        @test plain.t == sol.t == 0:4
        @test sol.statistics.accepted == plain.statistics.accepted
        @test sol.statistics.transport_rejections == 0
        known = [1, 3, 4, 5]
        @test size(plain.columns.thickness) == (_posed_n + 1, 5)
        @test all(isfinite, plain.columns.thickness)
        # The columns move: the reading at 1 s is not that of any other time.
        @test all(
            k -> plain.columns.thickness[:, k] != plain.columns.thickness[:, 2],
            known,
        )
        @test all(isnan, sol.columns.thickness[:, 2])
        @test sol.columns.thickness[:, known] == plain.columns.thickness[:, known]
        @test size(plain.columns.base) == (_posed_n + 1, 2)
        @test sol.columns.base == plain.columns.base
        for name in (:thickness_history, :row_tilt, :row_alternation, :corner_fraction)
            series, expected = sol.extras[name], plain.extras[name]
            @test isnan(series[2]) && isfinite(expected[2])
            @test series[known] == expected[known]
        end
    end
    return nothing
end

@testset "an output the residual cannot evaluate leaves the columns' thicknesses unknown: $(energy) form" for energy in
                                                                                                              (
    _fast() ? (:temperature,) : (:temperature, :enthalpy)
)
    _posed_unknown_output(energy)
end
