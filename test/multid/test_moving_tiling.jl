using Test
using Random
using SparseArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Closures: PotentialClosure, NodeDirections, held_positions
using Pyrolysis.ColoredJacobian
using Pyrolysis.ColoredJacobian:
    _MULTIPLIER_SHIFT,
    _adjacency,
    _cell_tiling,
    _chunk_width,
    _column_colors,
    _conflict_free,
    _greedy_colors,
    _held_pattern,
    _held_unknowns,
    _largest_row,
    _lattice,
    _moving_colors,
    _node_indices,
    _node_tiling,
    _nodes_of,
    _pattern_reach,
    _tiled_colors,
    _within
using Pyrolysis.Integration: setup

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))

# The colors of the Jacobian's columns on a moving mesh of more than one dimension: on
# a lattice of quadrilaterals a periodic tiling of its cells and one of its nodes,
# where they are valid and as few as the widest row of the pattern; elsewhere the
# greedy search. The coordinates the closure never moves take the color 0, no color.

_nodes(n, ℓ) = collect(range(0.0, ℓ; length = n + 1))
_radii(n) = 0.01 .+ _nodes(n, 0.01)
_slab(nx, nz) = box_mesh(_nodes(nx, 0.02), _nodes(nz, 0.01))
_section(nr, nz) = box_mesh(_nodes(nr, 0.02), _nodes(nz, 0.01); coordinates = Cylindrical())

# ============================================================================
# The problems
# ============================================================================

# Wood that chars and releases a gas: three components.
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

# The setup of the wood on the moving `mesh`, hot enough to react, heated on the side
# `heated` and adiabatic on the others.
function _moving(mesh; heated = :top, options...)
    flux = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0)
    problem = PyrolysisProblem(
        mesh = mesh,
        material = _wood(),
        bc_set = BoundaryConditionSet(thermal = NamedTuple{(heated,)}((flux,))),
        T_initial = x -> 600.0 + 2e4 * x[end] + 5e3 * x[1],
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 1.0),
    )
    return setup(problem; use_ale = true, options...)
end

# The slab of 20 × 10 cells under the column closure, which several testsets read.
const _SLAB = _moving(_slab(20, 10); closure = :column)

# The start of `cp` and a state beside it.
_states(cp) = (cp.u0, cp.u0 .* (1 .+ 0.01 .* sin.(1:length(cp.u0))))

# What the coloring of `cp` reads: the pattern, the held unknowns, the tiling or
# `nothing`, the greedy search's colors and count, and the widest row.
function _coloring(cp)
    def, S = cp.def, cp.jacobian.pattern
    held = _held_unknowns(def)
    tiled = _tiled_colors(S, def.layout, def.setup.topology, _pattern_reach(def), held)
    greedy, n_greedy = _greedy_colors(S)
    return (; S, held, tiled, greedy, n_greedy, widest = _largest_row(S))
end

# Whether the columns of every row of `S` that have a color differ in it.
function _rows_differ(S, colors)
    rows = sparse(transpose(S))
    return all(axes(rows, 2)) do r
        allunique(filter(!iszero, colors[rowvals(rows)[nzrange(rows, r)]]))
    end
end

# Whether the held columns are those without a color, and the others hold `1:K`.
_colored(colors, K, ::Nothing) = all(in(1:K), colors)
_colored(colors, K, held) =
    all(iszero, colors[held]) && all(in(1:K), colors[.!held]) && any(held)

# ============================================================================
# The two tilings
# ============================================================================

# The nodes of the cells within two faces of a cell are read from the mesh's own
# adjacency. Away from the sides they are 24, so 24 colors are the fewest that tell
# them apart, and each of the 24 is used once.
function _node_colors_differ(nx, nz)
    K, w = _node_tiling(Val(2), 2)
    topo = _slab(nx, nz).topology
    index = _node_indices(topo, (nx, nz))
    colors = [mod(sum(w .* ij), K) for ij in index]
    adjacency = _adjacency(topo)
    clashes = 0
    interior = 0
    for (i, cell) in enumerate(CartesianIndices((nx, nz)))
        near = colors[_nodes_of(topo, _within(adjacency, i, 2))]
        clashes += !allunique(near)
        if 3 <= cell[1] <= nx - 2 && 3 <= cell[2] <= nz - 2
            interior += 1
            @test sort(near) == 0:23
        end
    end
    @test interior == (nx - 4) * (nz - 4)
    @test clashes == 0
end

@testset "the nodes of a lattice of quadrilaterals take 24 colors at reach 2" begin
    @test _node_tiling(Val(2), 2) == (24, (3, 4))
    @test _node_tiling(Val(2), 1) === nothing
    @test _node_tiling(Val(3), 1) === nothing
    @test _node_tiling(Val(3), 2) === nothing
    _node_colors_differ(20, 10)
    _node_colors_differ(40, 20)
end

# The color of the cell of zero-based lattice index `(i, j)`, of 13.
_cell_color(i, j) = mod(i + 5j, 13)

function _multipliers_keep_clear()
    layout, topo = _SLAB.def.layout, _SLAB.def.setup.topology
    dims = (20, 10)
    colors, _ = _moving_colors(
        layout,
        topo,
        dims,
        _cell_tiling(Val(2), 2),
        _node_tiling(Val(2), 2),
        _held_unknowns(_SLAB.def),
    )
    p = cell_width(layout) - 1
    clear = shifted = 0
    for (c, cell) in enumerate(CartesianIndices(dims))
        i, j = Tuple(cell) .- 1
        taken = (colors[multiplier_index(layout, c)] - 1) ÷ p
        about = [
            _cell_color(a, b) for a = max(i-1, 0):min(i+1, dims[1]-1) for
            b = max(j-1, 0):min(j+1, dims[2]-1)
        ]
        clear += !(taken in about)
        shifted += taken == mod(_cell_color(i, j) + _MULTIPLIER_SHIFT, 13)
    end
    @test clear == prod(dims)
    @test shifted == prod(dims)
    # The shifts that keep clear of the 3 × 3 cells about any cell.
    block = [_cell_color(a, b) for a = -1:1 for b = -1:1]
    @test [s for s = 0:12 if !(s in block)] == [2, 3, 10, 11]
    @test _MULTIPLIER_SHIFT in (2, 3, 10, 11)
end

@testset "a multiplier takes the color of a cell that none of the 3 × 3 cells about it holds" begin
    _multipliers_keep_clear()
end

# ============================================================================
# The lattices that take the tiling
# ============================================================================

# With three components a cell's block has four places before the multiplier's: the
# widest row reads those masses and energies of 13 cells and the 24 nodes about
# them, in each component of the position that some node moves in. Under the column
# closure along an axis that is one component; between slip walls, and where the
# columns are the rays of a sector, both.
function _takes_the_tiling(name, cp, K)
    c = _coloring(cp)
    @info "$name: the tiling" colors = cp.jacobian.n_colors widest = c.widest greedy =
        c.n_greedy held = c.held === nothing ? 0 : count(c.held)
    @test c.tiled !== nothing
    @test cp.jacobian.n_colors == K == c.widest
    @test K < c.n_greedy
    c.tiled === nothing && return nothing
    colors, n = c.tiled
    @test n == K
    @test _column_colors(c.S, cp.def) == c.tiled
    @test _colored(colors, K, c.held)
    @test _rows_differ(c.S, colors)
    return nothing
end

# Each lattice, its problem's setup and its count of colors.
const _TILED = (
    ("a slab of 20 × 10", () -> _SLAB, 76),
    (
        "a meridian section of 20 × 10, axial columns",
        () -> _moving(_section(20, 10); closure = :column),
        76,
    ),
    (
        "a meridian section of 10 × 20, radial columns",
        () -> _moving(
            box_mesh(
                _nodes(10, 0.01),
                _nodes(20, 0.01);
                coordinates = Cylindrical(),
                columns = 1,
            );
            heated = :right,
            closure = :column,
        ),
        76,
    ),
    (
        "a slab of 20 × 10 between slip walls",
        () -> _moving(
            _slab(20, 10);
            closure = :potential,
            slip = (:left => 1, :right => 1),
        ),
        100,
    ),
    ("a slab of 40 × 20", () -> _moving(_slab(40, 20); closure = :column), 76),
    (
        "a meridian section of 40 × 20, axial columns",
        () -> _moving(_section(40, 20); closure = :column),
        76,
    ),
)

@testset "a moving lattice of quadrilaterals takes the tiling, as many colors as its widest row: $(name)" for (
        name,
        build,
        K,
    ) in _TILED

    _takes_the_tiling(name, build(), K)
end

# A sector's columns are its rays, so its nodes are held in directions and no
# coordinate is held: every unknown takes a color.
function _sector_tiling()
    mesh = sector_mesh(_radii(20), _nodes(10, π / 3); pinned = (:inner,))
    cp = _moving(mesh; heated = :outer, closure = :column)
    @test cp.def.closure isa PotentialClosure{<:NodeDirections}
    @test _held_unknowns(cp.def) === nothing
    _takes_the_tiling("a sector of 20 × 10", cp, 100)
end

@testset "a moving lattice of quadrilaterals takes the tiling, as many colors as its widest row: a sector" begin
    _sector_tiling()
end

# Fourteen components: 13 cells of 15 masses and energies and 24 heights of nodes, in
# ten passes of 22 colors.
function _fourteen_components()
    topo = _slab(20, 10).topology
    layout =
        StateLayout(14, topo, TemperatureState(); moving = true, unknowns = :multipliers)
    closure = PotentialClosure(topo; columns = true)
    held = _held_unknowns(held_positions(closure), layout)
    S = _held_pattern(jacobian_pattern(layout, topo; closure, reach = 2), held)
    tiled = _tiled_colors(S, layout, topo, 2, held)
    @test tiled !== nothing
    tiled === nothing && return nothing
    colors, K = tiled
    n_greedy = last(_greedy_colors(S))
    @info "14 components on 20 × 10: the tiling" colors = K widest = _largest_row(S) greedy =
        n_greedy held = count(held)
    @test K == 219 == _largest_row(S)
    @test K < n_greedy
    @test _column_colors(S, layout, topo, 2, held) == tiled
    @test _colored(colors, K, held)
    @test _rows_differ(S, colors)
    @test _chunk_width(K) == 22
    @test cld(K, 24) == 10
    return nothing
end

@testset "a moving lattice of 14 components takes 219 colors, in ten passes" begin
    _fourteen_components()
end

# ============================================================================
# The meshes that keep the greedy search
# ============================================================================

# The colored Jacobian of `cp` equals dense automatic differentiation outside the held
# columns, at the start and beside it.
function _equals_dense(cp)
    cj = cp.jacobian
    for u in _states(cp)
        J = jacobian!(jac_prototype(cj), cj, u, 0.5)
        Jd = dense_jacobian(cp.def, cp.ws, u, 0.5)
        free = without_held_columns(Jd, cp, u, 0.5; J)
        @test isempty(missing_entries(free, cj.pattern))
        @test compare_entries(Matrix(J), free; rtol = 1e-12).passed
    end
end

# The tiling is refused: the greedy search's colors, but none on the held columns.
function _keeps_the_greedy_search(cp, c)
    @test c.tiled === nothing
    colors, K = _column_colors(c.S, cp.def)
    @test colors == [c.held[i] ? 0 : c.greedy[i] for i in eachindex(c.greedy)]
    @test K == c.n_greedy == cp.jacobian.n_colors
    @test count(iszero, colors) == count(c.held)
    @test _rows_differ(c.S, colors)
end

# The tiling is kept: valid, and as few colors as the widest row.
function _keeps_the_tiling(cp, c)
    colors, K = c.tiled
    @test _column_colors(c.S, cp.def) == c.tiled
    @test K == c.widest == cp.jacobian.n_colors
    @test _colored(colors, K, c.held)
    @test _rows_differ(c.S, colors)
end

# A mesh whose tiling is refused, or with `either` one on which the acceptance
# decides: a kept tiling and a refused one are each held to their own conditions, and
# the Jacobian to dense differentiation in both cases. `n_held` is the count of held
# coordinates from the mesh by hand.
function _greedy_member(name, cp, n_held; either = false)
    c = _coloring(cp)
    kept = c.tiled !== nothing
    @info "$name: the tiling is $(kept ? "kept" : "refused")" colors = cp.jacobian.n_colors widest =
        c.widest greedy = c.n_greedy held = count(c.held)
    @test count(c.held) == n_held
    if either && kept
        _keeps_the_tiling(cp, c)
    else
        _keeps_the_greedy_search(cp, c)
    end
    _equals_dense(cp)
end

# The slab of 20 × 10 through `cell_mesh`: its cells in the order `order`, each with
# its nodes listed as `corners` and its sides tagged by the reference axes these give.
function _slab_cells(order, corners, names)
    m = _slab(20, 10)
    cells = [m.topology.cells[i].nodes[collect(corners)] for i in order]
    tag = (i, k, s) -> names[k][s+1]
    return cell_mesh(m.positions, cells; tag, columns = 2, pinned = (:bottom,))
end

# The cells of the slab numbered at random: no lattice in their numbering.
_renumbered() = _slab_cells(
    shuffle(Xoshiro(5), 1:200),
    (1, 2, 3, 4),
    ((:left, :right), (:bottom, :top)),
)

# The cells in lattice order, each with its reference axes turned by a quarter: the
# first along the height, the second against the width. The cells' faces join them as
# a lattice, but a node's place in its cell is not its place in the lattice.
_turned_cells() = _slab_cells(1:200, (2, 4, 1, 3), ((:bottom, :top), (:right, :left)))

# Under the column closure the slab holds the 231 lateral coordinates of its 21 × 11
# nodes and the 21 heights of its base. A box between slip walls holds, on its 4 × 4 ×
# 4 nodes, the three coordinates of the 16 of its base and one more on the 12 others
# of each of four walls.
const _REFUSED = (
    ("a slab numbered at random", () -> _moving(_renumbered(); closure = :column), 252),
    (
        "a slab with deformation rows",
        () -> _moving(_slab(20, 10); closure = :column, deformation = true),
        252,
    ),
    (
        "a box of 3 × 3 × 3 hexahedra",
        () -> _moving(
            box_mesh(_nodes(3, 0.02), _nodes(3, 0.02), _nodes(3, 0.01));
            closure = :potential,
            slip = (:left => 1, :right => 1, :front => 2, :back => 2),
        ),
        96,
    ),
)

@testset "a moving mesh the tiling does not fit keeps the greedy search, its held positions without a color: $(name)" for (
        name,
        build,
        n_held,
    ) in _REFUSED

    _greedy_member(name, build(), n_held)
end

# Lattices on which the acceptance decides: the turned cells; an annulus, whose 26
# rings close the cells' tiling of period 13 and not the nodes' of period 6, its inner
# circle of 26 nodes pinned; and a box free of walls, whose base of 9 nodes is pinned.
const _DECIDED = (
    (
        "a slab whose cells list their nodes from another corner",
        () -> _moving(_turned_cells(); closure = :column),
        252,
    ),
    (
        "an annulus of 6 × 26",
        () -> _moving(
            annulus_mesh(_radii(6), 26; pinned = (:inner,));
            heated = :outer,
            closure = :potential,
        ),
        52,
    ),
    ("a box of 8 × 8", () -> _moving(_slab(8, 8); closure = :potential), 18),
)

@testset "a moving lattice keeps the tiling only where it is valid, and its Jacobian is right: $(name)" for (
        name,
        build,
        n_held,
    ) in _DECIDED

    cp = build()
    @test _lattice(cp.def.setup.topology) !== nothing
    _greedy_member(name, cp, n_held; either = true)
end

# ============================================================================
# The acceptance
# ============================================================================

function _acceptance()
    layout = _SLAB.def.layout
    c = _coloring(_SLAB)
    @test c.tiled !== nothing
    c.tiled === nothing && return nothing
    colors, K = c.tiled
    @test _conflict_free(c.S, colors, K, c.held)
    accepts(place, color) =
        _conflict_free(c.S, setindex!(copy(colors), color, place), K, c.held)

    # Cell (10, 5) and the cell to its right share nodes, so the row of the right
    # cell's multiplier reads both multipliers and the right cell's own masses: the
    # left cell's multiplier in the color of the right cell's first mass is a clash.
    cell = LinearIndices((20, 10))[10, 5]
    multiplier = multiplier_index(layout, cell)
    mass = mass_index(layout, cell + 1, 1)
    row = multiplier_index(layout, cell + 1)
    @test c.S[row, multiplier] && c.S[row, mass]
    clashing = setindex!(copy(colors), colors[mass], multiplier)
    @test _rows_differ(c.S, colors)
    @test !_rows_differ(c.S, clashing)
    @test !_conflict_free(c.S, clashing, K, c.held)

    # A held column's one entry, its diagonal, stands alone in its row, so no color
    # clashes there; the residual reads the unknown all the same, and its partials
    # would add to those of the color's other columns.
    held = findfirst(c.held)
    @test nnz(c.S[held, :]) == nnz(c.S[:, held]) == 1
    for color in (1, K)
        @test _rows_differ(c.S, setindex!(copy(colors), color, held))
        @test !accepts(held, color)
    end

    # An unknown that is not held without a color, and a color beyond the count.
    @test !c.held[mass]
    @test !accepts(mass, 0)
    @test !accepts(mass, K + 1)
    return nothing
end

@testset "the acceptance refuses a coloring with two columns of a color in one row" begin
    _acceptance()
end

# ============================================================================
# The Jacobian under both colorings
# ============================================================================

# Each stored entry is the same partial of the same residual under any valid
# coloring. The two run the residual at different dual-number widths, whose code the
# compiler may contract differently: the entries agree to round-off.
function _tiled_against_greedy()
    cj = _SLAB.jacobian
    c = _coloring(_SLAB)
    @test cj.n_colors == 76
    colors = [c.held[i] ? 0 : c.greedy[i] for i in eachindex(c.greedy)]
    greedy = ColoredJacobianCache(_SLAB.def, _SLAB.ws, c.S, c.S, colors, c.n_greedy)
    @test greedy.n_colors > cj.n_colors
    for (state, u) in zip(("the start", "a perturbed state"), _states(_SLAB))
        J = jacobian!(jac_prototype(cj), cj, u, 0.5)
        Jg = jacobian!(jac_prototype(greedy), greedy, u, 0.5)
        differing = count(!isequal(a, b) for (a, b) in zip(nonzeros(J), nonzeros(Jg)))
        @info "the tiling against the greedy search at $state" entries = nnz(J) differing
        @test compare_entries(Matrix(J), Matrix(Jg); rtol = 1e-13).passed
    end
end

@testset "the Jacobian of a moving lattice is the same under the tiling and the greedy search" begin
    _tiled_against_greedy()
end
