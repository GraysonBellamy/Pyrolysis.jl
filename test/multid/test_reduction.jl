using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.States: state_length
using Pyrolysis.Assembly: residual!
using Pyrolysis.Closures: BalanceRowClosure, PotentialClosure
using Pyrolysis.Integration: setup, consistent_state!
using Pyrolysis.ColoredJacobian:
    dense_jacobian,
    missing_entries,
    same_structure,
    compare_entries,
    jac_prototype,
    jacobian!

# A line and the same line as a box of `M` columns side by side, each column
# 1 m wide: every column has the line's unit cross section, so each box cell
# holds its line cell's volume, and a line state lifted to the box copies the
# masses and the energy unknown into every column unchanged, in both forms.
# Rows and unknowns per cell therefore compare directly; inventories summed
# over the box are `M` times the line's; series per unit area (temperatures,
# heat fluxes, the mass per exposed area) compare directly. The box's sides
# are adiabatic and, the gas not moving, impermeable, so each column is the
# line.
#
# Box cell of column `c` and line cell `l`, and box node of column line `a`
# and line node `b` (the first axis fastest).
cellid(c, l, M) = c + (l - 1) * M
nodeid(a, b, M) = a + (b - 1) * (M + 1)

function _wood()
    virgin = SolidComponent(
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
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(name = :wood, components = (virgin, char, gas), reactions = (rxn,))
end

_top() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)

# The residual-level deck: a 1 cm column of eight cells stretched by a tenth
# each, so the line's metric and the box's quadrature differ in more bits than
# on equal cells, from a graded start.
_T(z) = 600.0 + 2e4 * z
const _ξ = (z -> 450.0 - 1e4 * z, z -> 15.0 + 1e3 * z, z -> 0.5)

_deck_line() = PyrolysisProblem(
    mesh = stretched_mesh(0.01, 8, 1.1),
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = AdiabaticBC())),
    T_initial = _T,
    ξ_initial = collect(_ξ),
    tspan = (0.0, 1.0),
)

# The line's node heights `z`, to the last bit, as `M` columns.
_deck_box(M, z) = PyrolysisProblem(
    mesh = box_mesh(collect(0.0:1.0:M), z),
    material = _wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _top(),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> _T(x[2]),
    ξ_initial = [x -> f(x[2]) for f in _ξ],
    tspan = (0.0, 1.0),
)

const _SLIP = (:left => 1, :right => 1)

# The solids fill 0.87 to 0.99 of each cell, varying with depth, which
# `setup` warns of on a moving mesh.
_moving(problem; kwargs...) = @test_logs (:warn, r"do not fill") match_mode = :any setup(
    problem;
    use_ale = true,
    kwargs...,
)

# A prepared problem's type is large and differs with `M` (the Jacobian's dual
# width is part of it), so the helpers taking one do not specialize on it and
# each compiles once.

# Physical and trial states of the line: its start, a mixed reacting profile,
# a hot state, a perturbation of every unknown (the nodes by a twentieth of the
# thinnest cell, so they stay ordered), every mass and temperature negative,
# and the mixed state with the top cell emptied (its masses minus a thousandth
# of the mixed ones), so one boundary cell holds no conducting mass and its
# neighbours do.
function _states(@nospecialize(cp), top)
    L = cp.def.layout
    n = n_cells(L)
    s = cp.def.setup
    V = s.reference.volume
    cell(T, ξ) = begin
        u = copy(cp.u0)
        for i = 1:n
            m = Tuple(ξ(i) .* V[i])
            for j in eachindex(m)
                u[mass_index(L, i, j)] = m[j]
            end
            u[energy_index(L, i)] = energy_state_value(energy_state(L), s, T(i), m, i)
        end
        u
    end
    perturbed = cp.u0 .* (1 .+ 0.2 .* sin.(1:length(cp.u0)))
    if is_moving(L)
        h = minimum(s.reference.thickness)
        for nd = 1:n_nodes(L)
            r = position_index(L, nd)
            perturbed[r] = cp.u0[r] + 0.05h * sin(r)
        end
    end
    mixed = cell(
        i -> 450.0 + 300.0 * i / n,
        i -> (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n, 0.3),
    )
    emptied = copy(mixed)
    for j = 1:n_components(L)
        emptied[mass_index(L, top, j)] = -1e-3 * mixed[mass_index(L, top, j)]
    end
    return (;
        start = copy(cp.u0),
        mixed,
        hot = cell(i -> 950.0, i -> (300.0, 40.0, 1.0)),
        perturbed,
        negative = cell(i -> -300.0 - i, i -> (-450.0, -15.0i, -0.5)),
        emptied,
    )
end

# A line state as a box state, written from zeros so nothing is taken from the
# box's own start: every column a copy of the line, node `(a, b)` at
# `(a − 1, z_b)`; under node velocities every node of level `b` moves with the
# line's node `b`, laterally at rest. The multipliers stay zero.
function _lift(u1, @nospecialize(cp1), @nospecialize(cp2), M)
    L1, L2 = cp1.def.layout, cp2.def.layout
    u2 = zeros(state_length(L2))
    N = n_cells(L1)
    for l = 1:N, c = 1:M
        for j = 1:n_components(L1)
            u2[mass_index(L2, cellid(c, l, M), j)] = u1[mass_index(L1, l, j)]
        end
        u2[energy_index(L2, cellid(c, l, M))] = u1[energy_index(L1, l)]
    end
    is_moving(L2) || return u2
    for b = 1:(N+1), a = 1:(M+1)
        nd = nodeid(a, b, M)
        u2[position_index(L2, nd, 1)] = a - 1
        u2[position_index(L2, nd, 2)] = u1[position_index(L1, b)]
        if closure_unknowns(L2) === :velocities
            u2[velocity_index(L2, nd, 2)] = u1[velocity_index(L1, b)]
        end
    end
    return u2
end

const _T_EVAL = 0.5

function _residual(@nospecialize(cp), u)
    d = zeros(state_length(cp.def.layout))
    residual!(d, u, cp.def, _T_EVAL, cp.ws)
    return d
end

# The largest volume change rate of the line's latest evaluation, the scale of
# a closure row.
_θV(@nospecialize(cp)) = maximum(abs, cp.ws.contributions.θ .* cp.ws.derived.V_eval)

# Whether the (line, box) pairs of a row kind agree to `rtol` of the kind's
# scale, its largest line row or `floor` where that is larger; a kind whose
# line rows are all exactly zero must be exactly zero on the box. The worst
# row is reported where it does not.
function _agrees(kind, pairs; floor = 0.0, rtol = 1e-12)
    a, b = first.(pairs), last.(pairs)
    if all(iszero, a)
        ok = all(iszero, b)
        ok || @info "a kind exactly zero on the line is not on the box" kind row =
            argmax(abs.(b)) largest = maximum(abs, b)
        return ok
    end
    s = max(maximum(abs, a), floor)
    d = abs.(a .- b)
    k = argmax(d)
    ok = d[k] <= rtol * s
    ok || @info "a kind differs beyond its bound" kind row = k ratio = d[k] / s
    return ok
end

# Rows with no line counterpart held to `rtol` of a kind's scale `s`, exactly
# zero where `s` is.
function _small(kind, v, s; rtol = 1e-12)
    ok = s == 0 ? all(iszero, v) : maximum(abs, v) <= rtol * s
    ok ||
        @info "rows above their bound" kind row = argmax(abs.(v)) largest = maximum(abs, v) s
    return ok
end

# The mass rows per component, so no component is held to another's scale,
# and the energy rows.
function _cell_kinds(d1, d2, L1, L2, M)
    N = n_cells(L1)
    kinds = Pair{String,Vector{NTuple{2,Float64}}}[]
    for j = 1:n_components(L1)
        push!(
            kinds,
            "mass[$j]" => [
                (d1[mass_index(L1, l, j)], d2[mass_index(L2, cellid(c, l, M), j)]) for
                l = 1:N for c = 1:M
            ],
        )
    end
    push!(
        kinds,
        "energy" => [
            (d1[energy_index(L1, l)], d2[energy_index(L2, cellid(c, l, M))]) for l =
                1:N for c = 1:M
        ],
    )
    return kinds
end

function _cells_agree(d1, d2, L1, L2, M)
    for (kind, pairs) in _cell_kinds(d1, d2, L1, L2, M)
        @test _agrees(kind, pairs)
    end
end

# With no conducting mass a cell conducts nothing and its boundary face is
# insulated, on either side: every energy row is zero at `negative`, the
# emptied cell's at `emptied`.
function _empty_cells(name, d1, d2, L1, L2, M, top)
    if name === :negative
        @test all(i -> iszero(d1[energy_index(L1, i)]), 1:n_cells(L1))
        @test all(i -> iszero(d2[energy_index(L2, i)]), 1:n_cells(L2))
    elseif name === :emptied
        @test iszero(d1[energy_index(L1, top)])
        @test all(c -> iszero(d2[energy_index(L2, cellid(c, top, M))]), 1:M)
    end
end

# The vertical position rows of every node against the line's node of its
# level; returns the kind's scale.
function _vertical(d1, d2, L1, L2, M)
    N = n_cells(L1)
    pairs = [
        (d1[position_index(L1, b)], d2[position_index(L2, nodeid(a, b, M), 2)]) for
        b = 1:(N+1) for a = 1:(M+1)
    ]
    @test _agrees("vertical position", pairs)
    return maximum(p -> abs(p[1]), pairs)
end

_lateral(d2, L2, N, M, columns) =
    [d2[position_index(L2, nodeid(a, b, M), 1)] for b = 1:(N+1) for a in columns]

# The lifted start against the box's own start, per kind, to 1e-13 of the
# kind's scale; the multipliers after the box's consistent rule.
function _lifted_start(@nospecialize(cp1), @nospecialize(cp2), M)
    L1, L2 = cp1.def.layout, cp2.def.layout
    u2 = _lift(cp1.u0, cp1, cp2, M)
    for j = 1:n_components(L1)
        @test _agrees(
            "mass[$j]",
            [
                (u2[mass_index(L2, i, j)], cp2.u0[mass_index(L2, i, j)]) for
                i = 1:n_cells(L2)
            ];
            rtol = 1e-13,
        )
    end
    @test _agrees(
        "energy",
        [(u2[energy_index(L2, i)], cp2.u0[energy_index(L2, i)]) for i = 1:n_cells(L2)];
        rtol = 1e-13,
    )
    is_moving(L2) || return nothing
    for k = 1:2
        @test _agrees(
            "position[$k]",
            [
                (u2[position_index(L2, nd, k)], cp2.u0[position_index(L2, nd, k)]) for
                nd = 1:n_nodes(L2)
            ];
            rtol = 1e-13,
        )
    end
    if closure_unknowns(L2) === :velocities
        for k = 1:2
            @test _agrees(
                "velocity[$k]",
                [
                    (u2[velocity_index(L2, nd, k)], cp2.u0[velocity_index(L2, nd, k)]) for
                    nd = 1:n_nodes(L2)
                ];
                rtol = 1e-13,
            )
        end
    else
        consistent_state!(u2, cp2.def, cp2.ws, cp2.problem.tspan[1])
        @test _agrees(
            "multiplier",
            [
                (u2[multiplier_index(L2, i)], cp2.u0[multiplier_index(L2, i)]) for
                i = 1:n_cells(L2)
            ];
            rtol = 1e-13,
        )
    end
    return nothing
end

# Each state's assertions are a function of their own, and each testset only
# calls one, so no function compiles many testsets at once.
function _fixed_state(@nospecialize(cp1), @nospecialize(cp2), M, name, u1, top)
    L1, L2 = cp1.def.layout, cp2.def.layout
    d1 = _residual(cp1, u1)
    d2 = _residual(cp2, _lift(u1, cp1, cp2, M))
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, M)
    _empty_cells(name, d1, d2, L1, L2, M, top)
    return nothing
end

function _fixed_member(@nospecialize(cp1), @nospecialize(cp2), M, states, top, energy)
    @testset "fixed, M = $M, lifted start, $energy form" begin
        _lifted_start(cp1, cp2, M)
    end
    for (name, u1) in pairs(states)
        @testset "fixed, M = $M, $name, $energy form" begin
            _fixed_state(cp1, cp2, M, name, u1, top)
        end
    end
end

# Component `k` of the derived velocity of box node `(a, b)`.
_w(w, a, b, k, M) = w[2(nodeid(a, b, M)-1)+k]

# The lateral position rows of the walls are exactly zero, their component
# not being free; inside they are the round-off of the pairs of a vertical
# face.
function _lateral_rows(d2, L2, N, M, s_z)
    @test all(iszero, _lateral(d2, L2, N, M, (1, M + 1)))
    @test _small("lateral position inside", _lateral(d2, L2, N, M, 2:M), s_z)
    return nothing
end

# The consistent state of each side: the box's derived node velocities are
# the line's velocities, laterally zero on the walls and to round-off inside.
function _consistent_state(@nospecialize(cp1), @nospecialize(cp2), M, name, u1c, u2c, top)
    L1, L2 = cp1.def.layout, cp2.def.layout
    N = n_cells(L1)
    A = cp1.def.setup.reference.cross_section
    d1 = _residual(cp1, u1c)
    θV = _θV(cp1)
    d2 = _residual(cp2, u2c)
    w2 = copy(cp2.ws.derived.w)
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, M)
    _empty_cells(name, d1, d2, L1, L2, M, top)
    _lateral_rows(d2, L2, N, M, _vertical(d1, d2, L1, L2, M))
    vertical =
        [(u1c[velocity_index(L1, b)], _w(w2, a, b, 2, M)) for b = 1:(N+1) for a = 1:(M+1)]
    @test _agrees("node velocity", vertical; floor = θV / A)
    s_w = max(maximum(p -> abs(p[1]), vertical), θV / A)
    walls = [_w(w2, a, b, 1, M) for b = 1:(N+1) for a in (1, M + 1)]
    inside = [_w(w2, a, b, 1, M) for b = 1:(N+1) for a = 2:M]
    @test all(iszero, walls)
    @test _small("lateral node velocity inside", inside, s_w)
    return nothing
end

# Multipliers written level by level, the same bits in every column of a
# level and off the consistent ones, and the line moving with the box's
# derived velocities of column 1: the multiplier rows are the line's balance
# rows, the same expression of the same velocities, strain rates and
# volumes, and every column of a level moves with column 1 to round-off.
function _level_state(@nospecialize(cp1), @nospecialize(cp2), M, name, u1, u2c, top)
    L1, L2 = cp1.def.layout, cp2.def.layout
    N = n_cells(L1)
    A = cp1.def.setup.reference.cross_section
    row_node = cp1.def.closure.row_node
    u2 = copy(u2c)
    for l = 1:N
        φ = u2c[multiplier_index(L2, cellid(1, l, M))] * (1 + 0.2sin(l))
        for c = 1:M
            u2[multiplier_index(L2, cellid(c, l, M))] = φ
        end
    end
    d2 = _residual(cp2, u2)
    w2 = copy(cp2.ws.derived.w)
    v1 = copy(u1)
    for b = 1:(N+1)
        v1[velocity_index(L1, b)] = _w(w2, 1, b, 2, M)
    end
    d1 = _residual(cp1, v1)
    θV = _θV(cp1)
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, M)
    _empty_cells(name, d1, d2, L1, L2, M, top)
    _lateral_rows(d2, L2, N, M, _vertical(d1, d2, L1, L2, M))
    rows = [
        (d1[velocity_index(L1, row_node[l])], d2[multiplier_index(L2, cellid(c, l, M))]) for l = 1:N for c = 1:M
    ]
    @test _agrees("multiplier against balance", rows; floor = θV)
    s_w = max(maximum(b -> abs(v1[velocity_index(L1, b)]), 1:(N+1)), θV / A)
    spread = [_w(w2, a, b, 2, M) - _w(w2, 1, b, 2, M) for b = 1:(N+1) for a = 1:(M+1)]
    @test _small("node velocity across a level", spread, s_w)
    return nothing
end

function _potential_start(@nospecialize(cp1), @nospecialize(cp2), M)
    @test cp2.def.closure isa PotentialClosure
    _lifted_start(cp1, cp2, M)
    return nothing
end

# The box under the potential closure between slip walls against the line
# under its balance rows. The closure's unknowns are one multiplier per cell
# and its node velocities are derived, so the rows are compared at two
# algebraic states: the consistent state of each side, and level-lifted
# multipliers.
function _potential_member(@nospecialize(cp1), @nospecialize(cp2), M, states, top, energy)
    @testset "potential, M = $M, lifted start, $energy form" begin
        _potential_start(cp1, cp2, M)
    end
    for (name, u1) in pairs(states)
        u1c = copy(u1)
        consistent_state!(u1c, cp1.def, cp1.ws, _T_EVAL)
        u2c = _lift(u1c, cp1, cp2, M)
        consistent_state!(u2c, cp2.def, cp2.ws, _T_EVAL)
        @testset "potential (consistent), M = $M, $name, $energy form" begin
            _consistent_state(cp1, cp2, M, name, u1c, u2c, top)
        end
        @testset "potential (level-lifted), M = $M, $name, $energy form" begin
            _level_state(cp1, cp2, M, name, u1, u2c, top)
        end
    end
end

function _balance_start(@nospecialize(cp1), @nospecialize(cp2))
    @test cp2.def.closure isa BalanceRowClosure
    @test length(cp2.def.closure.ties) == n_cells(cp1.def.layout)
    _lifted_start(cp1, cp2, 1)
    return nothing
end

# The single column under its balance rows: its velocity rows are the line's,
# the lateral rows and the ties vanish on a lifted state.
function _balance_state(@nospecialize(cp1), @nospecialize(cp2), name, u1, top)
    L1, L2 = cp1.def.layout, cp2.def.layout
    N = n_cells(L1)
    d1 = _residual(cp1, u1)
    θV = _θV(cp1)
    d2 = _residual(cp2, _lift(u1, cp1, cp2, 1))
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, 1)
    _empty_cells(name, d1, d2, L1, L2, 1, top)
    _vertical(d1, d2, L1, L2, 1)
    @test all(iszero, _lateral(d2, L2, N, 1, 1:2))
    velocity = [
        (d1[velocity_index(L1, b)], d2[velocity_index(L2, nodeid(1, b, 1), 2)]) for
        b = 1:(N+1)
    ]
    # The pinned right node's row against the line's pinned row.
    push!(velocity, (d1[velocity_index(L1, 1)], d2[velocity_index(L2, nodeid(2, 1, 1), 2)]))
    @test _agrees("velocity", velocity; floor = θV)
    ties = [d2[velocity_index(L2, nodeid(2, b, 1), 2)] for b = 2:(N+1)]
    @test all(iszero, ties)
    @test all(iszero, [d2[velocity_index(L2, nd, 1)] for nd = 1:n_nodes(L2)])
    return nothing
end

function _balance_member(@nospecialize(cp1), @nospecialize(cp2), states, top, energy)
    @testset "balance, M = 1, lifted start, $energy form" begin
        _balance_start(cp1, cp2)
    end
    for (name, u1) in pairs(states)
        @testset "balance, M = 1, $name, $energy form" begin
            _balance_state(cp1, cp2, name, u1, top)
        end
    end
end

# Each box cell's centroid is at the middle of its column and of its line
# cell, each node at its column line and its line node's height; the
# centroids to round-off of the box's width.
function _maps(@nospecialize(cp1), @nospecialize(cp2), M)
    _residual(cp1, cp1.u0)
    _residual(cp2, cp2.u0)
    z_c = [cp1.ws.derived.geometry.cell_center[l][1] for l = 1:n_cells(cp1.def.layout)]
    centres = cp2.ws.derived.geometry.cell_center
    z = cp1.def.setup.reference.positions
    nodes = cp2.problem.mesh.positions
    N = length(z_c)
    @test all(
        isapprox(centres[cellid(c, l, M)], SVector(c - 0.5, z_c[l]); atol = 1e-14M) for
        l = 1:N for c = 1:M
    )
    @test all(
        nodes[nodeid(a, b, M)] == SVector(a - 1.0, z[b]) for b = 1:(N+1) for a = 1:(M+1)
    )
end

@testset "the box of M columns reproduces the line's rows: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    line = _deck_line()
    cp1f = setup(line; energy_state = energy)
    cp1m = _moving(line; energy_state = energy)
    z = cp1m.def.setup.reference.positions
    @test z == cp1f.def.setup.reference.positions
    topo = cp1m.def.setup.topology
    top = topo.faces[only(boundary_faces(topo, :top))].cells[1]
    fixed_states, moving_states = _states(cp1f, top), _states(cp1m, top)
    for M in (1, 2, 4)
        box = _deck_box(M, z)
        cp2 = setup(box; energy_state = energy)
        @testset "cell and node maps, M = $M, $energy form" begin
            _maps(cp1f, cp2, M)
        end
        _fixed_member(cp1f, cp2, M, fixed_states, top, energy)
        cp2 = _moving(box; energy_state = energy, slip = _SLIP)
        _potential_member(cp1m, cp2, M, moving_states, top, energy)
        if M == 1
            cp2 = _moving(box; energy_state = energy, closure = :balance)
            _balance_member(cp1m, cp2, moving_states, top, energy)
        end
    end
end

# After integration, in the full tier only: the pull-request workflow sets
# `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# A uniform 1 cm column of twenty cells of the same wood from 300 K under the
# same heating, for a minute, and the box of `M` such columns, both through
# `solve`; the box's fields are read from its snapshots, kept at the output
# times.
const _N = 20
const _SAVEAT = collect(0.0:10.0:60.0)

_integrated_line() = PyrolysisProblem(
    mesh = uniform_mesh(0.01, _N),
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = AdiabaticBC())),
    T_initial = z -> 300.0,
    ξ_initial = [z -> 450.0, z -> 15.0, z -> 0.5],
    tspan = (0.0, 60.0),
)

_integrated_box(M) = PyrolysisProblem(
    mesh = box_mesh(collect(0.0:1.0:M), collect(range(0.0, 0.01; length = _N + 1))),
    material = _wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _top(),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 60.0),
)

_solved(problem; kwargs...) = solve(problem; saveat = _SAVEAT, kwargs...)

_counts(@nospecialize(s)) = (s.statistics.accepted, s.statistics.rejected)

# The largest differences of the box from the line over the output times:
# every cell temperature, the spread of a level across the columns, the
# surface and bottom temperatures, the inventories over `M` relative to the
# line's, and on a moving mesh the top of every column line.
function _differences(@nospecialize(line), @nospecialize(box), M)
    T, spread, top = 0.0, 0.0, 0.0
    for k in eachindex(box.t)
        snap = snapshot(box, k)
        for l = 1:_N, c = 1:M
            T = max(T, abs(snap.T[cellid(c, l, M)] - line.T[l, k]))
            spread = max(spread, abs(snap.T[cellid(c, l, M)] - snap.T[cellid(1, l, M)]))
        end
        isempty(line.z) && continue
        for a = 1:(M+1)
            top = max(top, abs(snap.x[nodeid(a, _N + 1, M)][2] - line.z[end, k]))
        end
    end
    relative(a, b) = maximum(abs.(a ./ M .- b) ./ abs.(b))
    return (;
        T,
        spread,
        top,
        surface = maximum(abs, box.surface_T .- line.surface_T),
        bottom = maximum(abs, box.boundary_T[:bottom] .- line.boundary_T[:bottom]),
        mass = relative(box.extras.live_mass, line.extras.live_mass),
        energy = relative(box.extras.live_energy, line.extras.live_energy),
    )
end

# The same steps and the same temperatures to round-off of the tolerance.
function _strict(@nospecialize(line), @nospecialize(box), M)
    @test line.retcode === box.retcode === :Success
    @test snapshot_times(box) == box.t == line.t
    @test _counts(box) == _counts(line)
    d = _differences(line, box, M)
    @test d.T <= 1e-8
    @test d.spread <= 1e-10
    @test d.surface <= 1e-8 && d.bottom <= 1e-8
    @test d.mass <= 1e-12 && d.energy <= 1e-12
    return nothing
end

# The first step is 0.1 s on both sides. At the default first step of 1e-4 s
# from a uniform start the first error estimate is round-off, and the next
# step amplifies it to the size of the tolerance, so two problems that differ
# only in the last bits of their arithmetic take different steps. Step times
# are not compared: at a relative tolerance of 1e-8 they differ by about 2e-6
# relative, with the same counts.
function _fixed_first_step(energy, reltol)
    line = _solved(_integrated_line(); energy_state = energy, reltol, dt = 0.1)
    for M in (1, 2, 4)
        box = _solved(_integrated_box(M); energy_state = energy, reltol, dt = 0.1)
        @testset "fixed, M = $M, first step 0.1 s, reltol $reltol, $energy form" begin
            _strict(line, box, M)
        end
    end
end

# At the default first step the round-off of the first error estimate
# (2e-14 on the line, up to 3.3e-14 on a box, at a tolerance of 1e-6) moves
# the steps, so the box is held to a tolerance statement: its counts within
# twice the largest measured difference (4 rejected steps, inventory form,
# 1e-8, M = 4), its temperatures within ten times the largest difference
# measured over the output times, `M` and the forms, as a multiple of the
# tolerance (4.29e-5 K at 1e-6, inventory form, M = 2; 1.45e-6 K at 1e-8,
# inventory form, M = 4).
const _DEFAULT_STEP_BOUND = Dict(1e-6 => 430, 1e-8 => 1450)

function _default(@nospecialize(line), @nospecialize(box), M, reltol)
    @test line.retcode === box.retcode === :Success
    @test all(abs.(_counts(box) .- _counts(line)) .<= 8)
    @test _differences(line, box, M).T <= _DEFAULT_STEP_BOUND[reltol] * reltol
    return nothing
end

function _default_first_step(energy, reltol)
    line = _solved(_integrated_line(); energy_state = energy, reltol)
    for M in (1, 2, 4)
        box = _solved(_integrated_box(M); energy_state = energy, reltol)
        @testset "fixed, M = $M, default first step, reltol $reltol, $energy form" begin
            _default(line, box, M, reltol)
        end
    end
end

# A moving box against the line under its balance rows: the box's error
# norms average over rows the line does not have, so the steps differ and the
# difference is the integrators' error, falling with the tolerance.
function _falls(@nospecialize(lines), @nospecialize(boxes), M, member)
    @info "steps of the line and the box ($member, M = $M), reltol 1e-6 and 1e-8" line =
        _counts.(lines) box = _counts.(boxes)
    @test all(s -> s.retcode === :Success, (lines..., boxes...))
    coarse, fine = _differences(lines[1], boxes[1], M), _differences(lines[2], boxes[2], M)
    @test coarse.T <= 3e-5 && fine.T <= 1e-6
    @test fine.T <= coarse.T / 10
    @test coarse.top <= 1e-10 && fine.top <= coarse.top / 10
    @test coarse.spread <= 1e-10 && fine.spread <= 1e-10
    @test all(b -> b.statistics.largest_constraint_residual <= 1, boxes)
    return nothing
end

function _moving_members(energy)
    solved(problem; kwargs...) = [
        _solved(
            problem;
            energy_state = energy,
            reltol,
            dt = 0.1,
            use_ale = true,
            kwargs...,
        ) for reltol in (1e-6, 1e-8)
    ]
    lines = solved(_integrated_line())
    for M in (1, 2, 4)
        boxes = solved(_integrated_box(M); slip = _SLIP)
        @testset "potential, M = $M, after integration, $energy form" begin
            _falls(lines, boxes, M, "potential")
        end
    end
    boxes = solved(_integrated_box(1); closure = :balance)
    @testset "balance, M = 1, after integration, $energy form" begin
        _falls(lines, boxes, 1, "balance")
    end
end

if !_fast()
    @testset "the box of M columns reproduces the line after integration: $(energy) form" for energy in
                                                                                              (
        :temperature,
        :enthalpy,
    )
        for reltol in (1e-6, 1e-8)
            _fixed_first_step(energy, reltol)
            _default_first_step(energy, reltol)
        end
        _moving_members(energy)
    end
end

# The pattern holds every nonzero of the dense Jacobian and the colored
# Jacobian equals it entry by entry, at a state where the residual is finite.
function _contained(@nospecialize(cp), u)
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    du = zeros(length(u))
    residual!(du, u, def, _T_EVAL, ws)
    @test all(isfinite, du)
    Jd = dense_jacobian(def, ws, u, _T_EVAL)
    @test all(isfinite, Jd)
    @test isempty(missing_entries(Jd, cj.pattern))
    J = jacobian!(jac_prototype(cj), cj, u, _T_EVAL)
    @test same_structure(J, cj.pattern)
    @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
    return nothing
end

@testset "the box's colored Jacobian at trial states: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    line = _deck_line()
    cp1f = setup(line; energy_state = energy)
    cp1m = _moving(line; energy_state = energy)
    z = cp1m.def.setup.reference.positions
    topo = cp1m.def.setup.topology
    top = topo.faces[only(boundary_faces(topo, :top))].cells[1]
    fixed_states, moving_states = _states(cp1f, top), _states(cp1m, top)
    box = _deck_box(2, z)
    members = (
        ("fixed, M = 2", cp1f, setup(box; energy_state = energy), 2, fixed_states),
        (
            "potential closure, M = 2",
            cp1m,
            _moving(box; energy_state = energy, slip = _SLIP),
            2,
            moving_states,
        ),
        (
            "balance rows, M = 1",
            cp1m,
            _moving(_deck_box(1, z); energy_state = energy, closure = :balance),
            1,
            moving_states,
        ),
    )
    for (name, cp1, cp2, M, states) in members, state in (:perturbed, :negative, :emptied)
        @testset "$name, $state" begin
            _contained(cp2, _lift(states[state], cp1, cp2, M))
        end
    end
end
