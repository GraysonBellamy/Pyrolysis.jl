using Test
using SparseArrays
using StaticArrays: SVector
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.ColoredJacobian
using Pyrolysis.ColoredJacobian:
    _column_colors,
    _colored_pattern,
    _greedy_colors,
    _tiled_colors,
    _lattice,
    _largest_row,
    _cell_tiling,
    _conflict_free,
    _pattern_reach,
    _held_unknowns,
    ColoredPass
using Pyrolysis.Integration: setup, consistent_state!

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lateral_law.jl"))

# The colors of a fixed lattice come from a periodic tiling of its cells where
# that tiling is valid on the pattern and takes as many colors as its largest
# row; every other mesh, and every line, takes the greedy coloring.

_nodes(n) = collect(range(0.0, 0.01; length = n + 1))
_radii(n) = collect(range(0.01, 0.02; length = n + 1))

# The pattern of a fixed mesh of two components at `reach`, its layout and
# topology.
function _fixed(mesh, reach)
    topo = mesh.topology
    layout = StateLayout(2, topo, TemperatureState())
    return jacobian_pattern(layout, topo; reach), layout, topo
end

# Whether the columns of every row of `S` differ in color.
function _rows_differ(S, colors)
    rows = sparse(transpose(S))
    return all(r -> allunique(colors[rowvals(rows)[nzrange(rows, r)]]), axes(rows, 2))
end

# Lattices that hold the stencil, each with its reach and the tiling's cell
# colors: across the seam of an annulus the tiling is valid where the ring
# count is a multiple of its period along the rings (5 at reach 1, 13 at 2).
const _TILED = (
    ("a box of 7 × 6", box_mesh(_nodes(7), _nodes(6)), 1, 5),
    ("a box of 9 × 8", box_mesh(_nodes(9), _nodes(8)), 2, 13),
    ("a box of 5 × 4 × 6 hexahedra", box_mesh(_nodes(5), _nodes(4), _nodes(6)), 1, 7),
    ("a sector of 6 × 6", sector_mesh(_radii(6), _nodes(6) .* 100), 1, 5),
    ("an annulus of 4 × 25", annulus_mesh(_radii(4), 25), 1, 5),
    ("an annulus of 6 × 26", annulus_mesh(_radii(6), 26), 2, 13),
)

@testset "a tiling is valid and reaches the largest row: $(name)" for (
        name,
        mesh,
        reach,
        K,
    ) in _TILED

    S, layout, topo = _fixed(mesh, reach)
    c = cell_width(layout)
    tiled = _tiled_colors(S, layout, topo, reach)
    @test tiled !== nothing
    colors, n = _column_colors(S, layout, topo, reach)
    @test (colors, n) == tiled
    @test n == K * c == _largest_row(S)
    @test sort!(unique(colors)) == 1:n
    @test _rows_differ(S, colors)
    @test n < last(_greedy_colors(S))
end

@testset "the lattices" begin
    @test _lattice(box_mesh(_nodes(7), _nodes(6)).topology) == ((7, 6), (false, false))
    @test _lattice(box_mesh(_nodes(2), _nodes(2), _nodes(3)).topology) ==
          ((2, 2, 3), (false, false, false))
    @test _lattice(annulus_mesh(_radii(4), 24).topology) == ((4, 24), (false, true))
end

# A box of 7 × 6 cells through `cell_mesh`, its cells in the order `order`.
function _box_cells(order)
    m = box_mesh(_nodes(7), _nodes(6))
    cells = [m.topology.cells[i].nodes for i in order]
    tag = (i, k, s) -> ((:left, :right), (:bottom, :top))[k][s+1]
    return cell_mesh(m.positions, cells; tag)
end

# Meshes whose tiling is not valid (the annuli of 24 rings), not optimal (the
# boxes too narrow or too low for the stencil: their largest row is smaller
# than the tiling's count) or not built (cells out of lattice order, a line).
const _GREEDY = (
    ("a box of one column", box_mesh(_nodes(1), _nodes(8)), 1),
    ("a box of two columns", box_mesh(_nodes(2), _nodes(8)), 1),
    ("a box of four rows at reach 2", box_mesh(_nodes(6), _nodes(4)), 2),
    ("hexahedra of 2 × 2 × 3", box_mesh(_nodes(2), _nodes(2), _nodes(3)), 1),
    ("an annulus of 24 rings at reach 1", annulus_mesh(_radii(4), 24), 1),
    ("an annulus of 24 rings at reach 2", annulus_mesh(_radii(6), 24), 2),
    ("a box out of lattice order", _box_cells([3, 1, 2, 4:42...]), 1),
    ("a line", uniform_mesh(0.01, 10), 1),
)

@testset "the greedy coloring where the tiling is not kept: $(name)" for (
        name,
        mesh,
        reach,
    ) in _GREEDY

    S, layout, topo = _fixed(mesh, reach)
    topo isa MeshTopology{1} || @test _tiled_colors(S, layout, topo, reach) === nothing
    colors, n = _column_colors(S, layout, topo, reach)
    @test (colors, n) == _greedy_colors(S)
    @test _rows_differ(S, colors)
end

# At reach 2 the 25 cells within two faces of a hexahedron do not tile the
# lattice, so no periodic coloring of the cells reaches the largest row and
# none is tried: a 5 × 5 × 5 box, a lattice whose middle cell's row holds all
# 25 cells, keeps the greedy coloring.
@testset "hexahedra take no tiling at reach 2" begin
    @test _cell_tiling(Val(3), 2) === nothing
    S, layout, topo = _fixed(box_mesh(_nodes(5), _nodes(5), _nodes(5)), 2)
    @test _lattice(topo) == ((5, 5, 5), (false, false, false))
    @test _largest_row(S) == 25 * cell_width(layout)
    @test _tiled_colors(S, layout, topo, 2) === nothing
    @test _column_colors(S, layout, topo, 2) == _greedy_colors(S)
end

# The validity check takes a coloring in which every column holds one of the
# `K` colors: the tiling's colors of the 7 × 6 box pass it, and the same
# colors with one column's color set to 0, or to `K + 1`, are refused.
@testset "a column without a color or beyond the count is refused" begin
    S, layout, topo = _fixed(box_mesh(_nodes(7), _nodes(6)), 1)
    colors, K = _tiled_colors(S, layout, topo, 1)
    @test _conflict_free(S, colors, K)
    for color in (0, K + 1)
        refused = copy(colors)
        refused[17] = color
        @test !_conflict_free(S, refused, K)
    end
end

@testset "a box through cell_mesh in lattice order is a lattice" begin
    S, layout, topo = _fixed(_box_cells(1:42), 1)
    @test _lattice(topo) == ((7, 6), (false, false))
    @test last(_column_colors(S, layout, topo, 1)) == 5 * cell_width(layout)
end

# Wood that chars and releases a gas on `mesh`, under the thermal conditions
# `thermal` (a tag they do not name is adiabatic), from the temperature field
# `T_initial`.
function _heated(mesh, thermal, T_initial)
    wood = Material(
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
    return PyrolysisProblem(
        mesh = mesh,
        material = wood,
        bc_set = BoundaryConditionSet(thermal = thermal),
        T_initial = T_initial,
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 1.0),
    )
end

_heat() = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0)

# A box of 6 × 5 cells heated on top, its nodes moved by `transform`.
_heated_box(transform = identity) = _heated(
    box_mesh(_nodes(6), _nodes(5); transform),
    (top = _heat(), bottom = AdiabaticBC(), left = AdiabaticBC(), right = AdiabaticBC()),
    x -> 600.0 + 2e4 * x[2],
)

# The box with its columns sheared, which widens the reach of its pattern.
_distorted_box() = _heated_box(x -> SVector(x[1] + 0.2 * x[2] * x[1] / 0.01, x[2]))

# A box of 5 × 4 × 6 hexahedra heated on top.
_heated_hexahedra() = _heated(
    box_mesh(_nodes(5), _nodes(4), _nodes(6)),
    (top = _heat(),),
    x -> 600.0 + 2e4 * x[3],
)

# An annulus of 4 × 25 cells heated on its outer circle.
_heated_annulus() = _heated(
    annulus_mesh(_radii(4), 25),
    (outer = _heat(),),
    x -> 600.0 + 2e4 * (hypot(x[1], x[2]) - 0.01),
)

# Each stored entry is the same partial of the same residual whatever the
# valid coloring: the Jacobian under the tiling equals the one under the
# greedy coloring. The two run the residual at different dual-number widths.
# At reach 1 the entries are the same bits; at reach 2, where the residual reads
# the neighbours' gradients, the compiler may contract the code of the two widths
# differently, and the entries agree to round-off. Each deck with the reach of
# its pattern and the tiling's colors of cells: the box at reach 1 and,
# distorted, at reach 2; hexahedra; an annulus whose tiling holds across the
# wrap of its 25 rings.
const _HEATED = (
    ("a box", _heated_box, 1, 5),
    ("a distorted box", _distorted_box, 2, 13),
    ("a box of 5 × 4 × 6 hexahedra", _heated_hexahedra, 1, 7),
    ("an annulus of 4 × 25", _heated_annulus, 1, 5),
)

# The deck keeps the tiling, `K c` colors, fewer than the greedy coloring of
# its pattern, which a second cache takes; `color_count`, which sets the width
# of the dense Jacobian, is the cache's count. At the start and at a perturbed
# state the two caches' Jacobians agree.
function _tiled_against_greedy(build, reach, K)
    cp = setup(build(); use_ale = false)
    cj = cp.jacobian
    S = cj.pattern
    @test _pattern_reach(cp.def) == reach
    @test cj.n_colors == K * cell_width(cp.def.layout)
    @test color_count(cp.def) == cj.n_colors
    greedy = ColoredJacobianCache(cp.def, cp.ws, S, S, _greedy_colors(S)...)
    @test greedy.n_colors > cj.n_colors
    u1 = cp.u0 .* (1 .+ 0.01 .* sin.(1:length(cp.u0)))
    for u in (cp.u0, u1)
        J = jacobian!(jac_prototype(cj), cj, u, 0.5)
        Jg = jacobian!(jac_prototype(greedy), greedy, u, 0.5)
        if reach == 1
            @test isequal(J, Jg)
        else
            @test compare_entries(Matrix(J), Matrix(Jg); rtol = 1e-13).passed
        end
    end
end

@testset "the Jacobian is the same under the tiling and the greedy coloring: $(name)" for (
        name,
        build,
        reach,
        K,
    ) in _HEATED

    _tiled_against_greedy(build, reach, K)
end

# On a moving mesh a cell row also reads the positions of the nodes of the cells it
# reaches, and the tiling gives the nodes colors of their own. This box is too small
# for it: its widest row, 96, is short of the tiling's 13 × 4 + 2 × 24 = 100 colors, so
# the cache takes the greedy coloring. The held columns, the two coordinates of each of
# the 7 nodes of the pinned base, take no color.
function _moving_box_colors()
    cp = setup(_heated_box(); use_ale = true, closure = :potential)
    cj = cp.jacobian
    S = cj.pattern
    layout, topology, reach = cp.def.layout, cp.def.setup.topology, _pattern_reach(cp.def)
    held = _held_unknowns(cp.def)
    @test is_moving(layout)
    @test count(held) == 14
    @test _largest_row(S) == 96
    @test _tiled_colors(S, layout, topology, reach, held) === nothing
    colors, K = _greedy_colors(S)
    @test _column_colors(S, cp.def) ==
          ([held[i] ? 0 : colors[i] for i in eachindex(colors)], K)
    @test cj.n_colors == K
    @test color_count(cp.def) == cj.n_colors
end

@testset "a moving box keeps the greedy coloring" begin
    _moving_box_colors()
end

# Every cell of `cp` hot, partly converted and at its own temperature and, where the
# state holds the history pair, its own conversion; the closure's unknowns those of the
# state.
function _hot_section(@nospecialize(cp))
    L, s = cp.def.layout, cp.def.setup
    u = copy(cp.u0)
    for i = 1:n_cells(L)
        m = (300.0, 40.0, 1.0) .* s.reference.volume[i]
        for j in eachindex(m)
            u[mass_index(L, i, j)] = m[j]
        end
        u[energy_index(L, i)] =
            energy_state_value(energy_state(L), s, 850.0 + 20.0 * sin(i), m, i)
        has_history(L) &&
            (u[history_index(L, i, 1)] = (0.4 + 0.1 * sin(i)) * u[history_index(L, i, 2)])
    end
    return consistent_state!(u, cp.def, cp.ws, 0.5)
end

# The colored Jacobian of `cp` against dense differentiation outside the held columns,
# at the start and at the hot state `hot`: the largest difference over its row's
# largest entry.
function _containment(@nospecialize(cp), hot)
    cj = cp.jacobian
    difference = 0.0
    for u in (cp.u0, hot)
        J = jacobian!(jac_prototype(cj), cj, u, 0.5)
        free = without_held_columns(dense_jacobian(cp.def, cp.ws, u, 0.5), cp, u, 0.5; J)
        @test isempty(missing_entries(free, cj.pattern))
        compared = compare_entries(Matrix(J), free; rtol = 1e-12)
        @test compared.passed
        difference = max(difference, 1e-12 * compared.worst_ratio)
    end
    return difference
end

# A section of 20 × 10 cells under the column closure whose cells carry the deformation
# gradient. A gradient's row reads the velocities of its cell's nodes, and with them the
# multipliers of the nine cells about its own, beside all that its cell's other rows
# read: wider than the tiling has colors, so the greedy colors are kept.
function _deforming_colors(; coordinates = Planar())
    problem = _heated(
        box_mesh(range(0.0, 0.02; length = 21), range(0.0, 0.01; length = 11); coordinates),
        (top = _heat(),),
        x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
    )
    cp = setup(problem; use_ale = true, closure = :column, deformation = true)
    def, cj = cp.def, cp.jacobian
    S = cj.pattern
    held = _held_unknowns(def)
    @test has_deformation(def.layout)
    # Every node's coordinate across the columns, and the heights of the 21 of the base.
    @test count(held) == 21 * 11 + 21
    @test _tiled_colors(S, def.layout, def.setup.topology, _pattern_reach(def), held) ===
          nothing
    greedy, K = _greedy_colors(S)
    colors = [held[i] ? 0 : greedy[i] for i in eachindex(greedy)]
    @test _column_colors(S, def) == (colors, K)
    @test _rows_differ(S, colors)
    @test cj.n_colors == K
    @test color_count(def) == cj.n_colors
    widest = _largest_row(S)
    @test cj.n_colors > widest
    return (; colors = cj.n_colors, widest, difference = _containment(cp, _hot_section(cp)))
end

@testset "a moving box that carries the deformation gradient keeps the greedy coloring" begin
    counts = _deforming_colors()
    @info "a slab of 20 × 10 cells with deformation rows" counts...
    @test counts.colors == 158
    @test counts.widest == 137
end

@testset "a moving meridian section that carries the deformation gradient keeps the greedy coloring" begin
    counts = _deforming_colors(; coordinates = Cylindrical())
    @info "a meridian section of 20 × 10 cells with deformation rows" counts...
end

# Under a lateral shrinkage law the state holds the cross-section area and its lateral
# rate beside the cells and the nodes, and every node moves along both axes. The
# coloring sees the pattern without the two rows that read every cell. Its widest row
# reads the three masses, the energy and the history pair of 13 cells, the two
# coordinates of the 24 nodes about them and the area, and the tiling takes as many
# colors: the lateral rate shares the color of a history unknown, which no row that
# reads the rate reads.
const _LAW_COLORS = 13 * 6 + 24 * 2 + 1

# A section of 20 × 10 cells under the law, 2 cm by 1 cm, set up on a moving mesh.
_section_under_law(; deformation = false, options...) = setup(
    lateral_section(
        box_mesh(range(0.0, 0.02; length = 21), range(0.0, 0.01; length = 11); options...),
    );
    use_ale = true,
    deformation,
)

# The colored Jacobian of a section under the law against dense differentiation, the hot
# state's area not the start's.
function _law_containment(@nospecialize(cp))
    area = area_index(cp.def.layout)
    hot = _hot_section(cp)
    @test hot[area] != cp.u0[area]
    return _containment(cp, hot)
end

function _law_colors(name, @nospecialize(cp); tiles)
    def, cj = cp.def, cp.jacobian
    colored = _colored_pattern(cj.pattern, dense_rows(def.layout))
    held = _held_unknowns(def)
    tiled =
        _tiled_colors(colored, def.layout, def.setup.topology, _pattern_reach(def), held)
    widest = _largest_row(colored)
    greedy, n_greedy = _greedy_colors(colored)
    if tiles
        @test tiled !== nothing
        @test cj.n_colors == widest == _LAW_COLORS
        @test _column_colors(colored, def) == tiled
        @test cj.n_colors < n_greedy
    else
        @test tiled === nothing
        @test _column_colors(colored, def) ==
              ([held[i] ? 0 : greedy[i] for i in eachindex(greedy)], n_greedy)
        @test cj.n_colors == n_greedy
    end
    @test color_count(def) == cj.n_colors
    @test _rows_differ(colored, first(_column_colors(colored, def)))
    @info "$name of 20 × 10 cells under a lateral shrinkage law" tiled = tiled !== nothing colors =
        cj.n_colors widest greedy = n_greedy held = count(held) difference =
        _law_containment(cp)
end

@testset "a lattice under a lateral shrinkage law is tiled at its widest row" begin
    _law_colors("a slab", _section_under_law(); tiles = true)
    _law_colors(
        "a meridian section",
        _section_under_law(; coordinates = Cylindrical());
        tiles = true,
    )
    # A deformation gradient's row reads the multipliers of the cells about its own and
    # the lateral rate beside all that its cell's other rows read: wider than the tiling
    # has colors, so the greedy colors are kept.
    _law_colors(
        "a slab with deformation rows",
        _section_under_law(; deformation = true);
        tiles = false,
    )
    _law_colors(
        "a meridian section with deformation rows",
        _section_under_law(; coordinates = Cylindrical(), deformation = true);
        tiles = false,
    )
end

# The passes of a Jacobian write their residuals into one vector: an evaluation
# writes every row, and a pass reads its partials before the next pass evaluates. A
# second cache that holds the same seeds with a residual vector for each pass gives
# the same Jacobian in every bit, at the start and at two perturbed states evaluated
# one after the other.
function _vector_for_each_pass(cj)
    passes = [ColoredPass(copy(p.x), copy(p.y), p.columns, p.slots) for p in cj.passes]
    return ColoredJacobianCache(
        cj.f!,
        passes,
        cj.pattern,
        cj.dense,
        cj.n_colors,
        cj.unseeded,
    )
end

function _shared_against_own(build, passes; options...)
    cp = setup(build(); options...)
    cj = cp.jacobian
    @test length(cj.passes) == passes >= 2
    @test all(p -> p.y === first(cj.passes).y, cj.passes)
    own = _vector_for_each_pass(cj)
    @test allunique(objectid(p.y) for p in own.passes)
    k = 1:length(cp.u0)
    for u in (cp.u0, cp.u0 .* (1 .+ 0.01 .* sin.(k)), cp.u0 .* (1 .- 0.02 .* cos.(k)))
        J = jacobian!(jac_prototype(cj), cj, u, 0.5)
        @test isequal(J, jacobian!(jac_prototype(own), own, u, 0.5))
    end
end

# Decks of more than one pass: the distorted box, 52 colors in 3 passes; the
# hexahedra, 28 in 2; the moving box under the greedy coloring, 96 in 4, whose held
# columns no pass seeds.
@testset "one residual vector for every pass gives the Jacobian of a vector for each: $(name)" for (
    name,
    build,
    passes,
    options,
) in (
    ("a distorted box", _distorted_box, 3, (; use_ale = false)),
    ("a box of 5 × 4 × 6 hexahedra", _heated_hexahedra, 2, (; use_ale = false)),
    ("a moving box", _heated_box, 4, (; use_ale = true, closure = :potential)),
)

    _shared_against_own(build, passes; options...)
end
