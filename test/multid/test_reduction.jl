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

# A box as copies of a line of `N` cells, for the helpers below: copy `c`
# lies between the copy lines at `x[c]` and `x[c + 1]` across the line, and
# each of its cells holds `a[c]` times its line cell's volume. The line runs
# along the box's axis `along`: the second, the copies columns side by side
# (the maps above), or the first, the copies rows stacked along `z` (the
# line's direction fastest). A helper given an integer `M` in its place takes
# the box above, `M` unit columns.
struct Copies
    N::Int
    x::Vector{Float64}
    a::Vector{Float64}
    along::Int
end

_copies(p::Copies, N) = p
_copies(M::Integer, N) = Copies(N, collect(0.0:1.0:M), ones(M), 2)
n_copies(p::Copies) = length(p.x) - 1

# Box cell of line cell `l` in copy `c`, and box node of line node `b` on copy
# line `a`.
_cell(p::Copies, l, c) = p.along == 2 ? cellid(c, l, n_copies(p)) : l + (c - 1) * p.N
_node(p::Copies, b, a) = p.along == 2 ? nodeid(a, b, n_copies(p)) : b + (a - 1) * (p.N + 1)

# The point of the box at `s` along the line and `x` across it.
_point(p::Copies, s, x) = p.along == 2 ? SVector(x, s) : SVector(s, x)

# The factor of each copy's energy unknown and energy rows: the copy's `a` in
# the inventory form, which is extensive, one for a temperature.
_energy_factors(p::Copies, L) = energy_state(L) isa EnthalpyState ? p.a : ones(n_copies(p))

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

_deck_line(mesh = stretched_mesh(0.01, 8, 1.1); bottom = AdiabaticBC()) = PyrolysisProblem(
    mesh = mesh,
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = bottom)),
    T_initial = _T,
    ξ_initial = collect(_ξ),
    tspan = (0.0, 1.0),
)

# The line's material and graded start on a box whose axis `k` runs along the
# line, under the conditions `thermal`.
_deck_box(mesh, k, thermal) = PyrolysisProblem(
    mesh = mesh,
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = thermal),
    T_initial = x -> _T(x[k]),
    ξ_initial = [x -> f(x[k]) for f in _ξ],
    tspan = (0.0, 1.0),
)

# The line's node heights `z`, to the last bit, as `M` columns.
_deck_box(M, z) = _deck_box(
    box_mesh(collect(0.0:1.0:M), z),
    2,
    (top = _top(), bottom = AdiabaticBC(), left = AdiabaticBC(), right = AdiabaticBC()),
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
# neighbours do. Collapsed and inverted cells are not states of these
# identities: the box takes the geometry's floors where the line has nothing
# to floor, so the two differ there inside the floors' band. Concentrations are
# given for a wood, a char and a gas; a material of two condensed components
# takes the first two.
function _states(@nospecialize(cp), top)
    L = cp.def.layout
    n = n_cells(L)
    s = cp.def.setup
    V = s.reference.volume
    cell(T, ξ) = begin
        u = copy(cp.u0)
        for i = 1:n
            m = ntuple(j -> ξ(i)[j] * V[i], n_components(L))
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
# box's own start: copy `c` holds the line's masses times `a[c]`, and its
# energy unknown times `a[c]` in the inventory form (a temperature unchanged);
# node `(a, b)` of the box above at `(a − 1, z_b)`, every node of a copy at its
# line node along the line and its copy line across it; under node velocities
# every node moves with its line node, at rest across the line. The
# multipliers stay zero.
function _lift(u1, @nospecialize(cp1), @nospecialize(cp2), copies)
    L1, L2 = cp1.def.layout, cp2.def.layout
    u2 = zeros(state_length(L2))
    N = n_cells(L1)
    p = _copies(copies, N)
    e = _energy_factors(p, L2)
    for l = 1:N, c = 1:n_copies(p)
        for j = 1:n_components(L1)
            u2[mass_index(L2, _cell(p, l, c), j)] = p.a[c] * u1[mass_index(L1, l, j)]
        end
        u2[energy_index(L2, _cell(p, l, c))] = e[c] * u1[energy_index(L1, l)]
    end
    is_moving(L2) || return u2
    for b = 1:(N+1), a = 1:(n_copies(p)+1)
        nd = _node(p, b, a)
        u2[position_index(L2, nd, 3 - p.along)] = p.x[a]
        u2[position_index(L2, nd, p.along)] = u1[position_index(L1, b)]
        if closure_unknowns(L2) === :velocities
            u2[velocity_index(L2, nd, p.along)] = u1[velocity_index(L1, b)]
        end
    end
    return u2
end

# The cell of a line's `:top` face.
function _top_cell(@nospecialize(cp))
    topo = cp.def.setup.topology
    return topo.faces[only(boundary_faces(topo, :top))].cells[1]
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
# and the energy rows; the box's rows of extensive unknowns (the masses, the
# inventory form's energy) divided by their copy's factor, so the scale of a
# kind is the line's.
function _cell_kinds(d1, d2, L1, L2, copies)
    N = n_cells(L1)
    p = _copies(copies, N)
    M = n_copies(p)
    e = _energy_factors(p, L2)
    mass(j, l, c) =
        (d1[mass_index(L1, l, j)], d2[mass_index(L2, _cell(p, l, c), j)] / p.a[c])
    energy(l, c) = (d1[energy_index(L1, l)], d2[energy_index(L2, _cell(p, l, c))] / e[c])
    kinds = Pair{String,Vector{NTuple{2,Float64}}}[]
    for j = 1:n_components(L1)
        push!(kinds, "mass[$j]" => [mass(j, l, c) for l = 1:N for c = 1:M])
    end
    push!(kinds, "energy" => [energy(l, c) for l = 1:N for c = 1:M])
    return kinds
end

function _cells_agree(d1, d2, L1, L2, copies)
    for (kind, pairs) in _cell_kinds(d1, d2, L1, L2, copies)
        @test _agrees(kind, pairs)
    end
end

# With no conducting mass a cell conducts nothing and its boundary face is
# insulated, on either side: every energy row is zero at `negative`, the
# emptied cell's at `emptied`.
function _empty_cells(name, d1, d2, L1, L2, copies, top)
    if name === :negative
        @test all(i -> iszero(d1[energy_index(L1, i)]), 1:n_cells(L1))
        @test all(i -> iszero(d2[energy_index(L2, i)]), 1:n_cells(L2))
    elseif name === :emptied
        p = _copies(copies, n_cells(L1))
        @test iszero(d1[energy_index(L1, top)])
        @test all(c -> iszero(d2[energy_index(L2, _cell(p, top, c))]), 1:n_copies(p))
    end
end

# The position rows along the line of every node against its line node's row;
# returns the kind's scale.
function _along(d1, d2, L1, L2, p::Copies)
    pairs = [
        (d1[position_index(L1, b)], d2[position_index(L2, _node(p, b, a), p.along)]) for
        b = 1:(p.N+1) for a = 1:(n_copies(p)+1)
    ]
    @test _agrees("position along the line", pairs)
    return maximum(q -> abs(q[1]), pairs)
end

# The position rows across the line of the nodes on the copy lines `lines`.
_across(d2, L2, p::Copies, lines) =
    [d2[position_index(L2, _node(p, b, a), 3 - p.along)] for b = 1:(p.N+1) for a in lines]

# Component `k` of the derived velocity of box node `nd`.
_w(w, nd, k) = w[2(nd-1)+k]

# The nodes of a meridian section on the axis, whose radial component is held;
# none on a planar box.
function _axis_nodes(@nospecialize(cp))
    mesh = cp.problem.mesh
    mesh.topology.coordinates isa Cylindrical || return Int[]
    return findall(x -> iszero(x[1]), mesh.positions)
end

# The lifted start against the box's own start, per kind, to 1e-13 of the
# kind's scale; the multipliers after the box's consistent rule.
function _lifted_start(@nospecialize(cp1), @nospecialize(cp2), copies)
    L1, L2 = cp1.def.layout, cp2.def.layout
    u2 = _lift(cp1.u0, cp1, cp2, copies)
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
function _fixed_state(@nospecialize(cp1), @nospecialize(cp2), copies, name, u1, top)
    L1, L2 = cp1.def.layout, cp2.def.layout
    d1 = _residual(cp1, u1)
    d2 = _residual(cp2, _lift(u1, cp1, cp2, copies))
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, copies)
    _empty_cells(name, d1, d2, L1, L2, copies, top)
    return nothing
end

function _fixed_member(
    @nospecialize(cp1),
    @nospecialize(cp2),
    copies,
    states,
    top,
    energy;
    member = "fixed",
)
    M = n_copies(_copies(copies, n_cells(cp1.def.layout)))
    @testset "$member, M = $M, lifted start, $energy form" begin
        _lifted_start(cp1, cp2, copies)
    end
    for (name, u1) in pairs(states)
        @testset "$member, M = $M, $name, $energy form" begin
            _fixed_state(cp1, cp2, copies, name, u1, top)
        end
    end
end

# The position rows across the line are exactly zero on the outer copy lines
# (slip walls, the axis), their component not being free, and the round-off of
# the pairs of a face along the line inside; the radial rows of the nodes on
# the axis are exactly zero.
function _across_rows(d2, L2, p::Copies, s, axis)
    M = n_copies(p)
    @test all(iszero, _across(d2, L2, p, (1, M + 1)))
    @test _small("position across inside", _across(d2, L2, p, 2:M), s)
    @test all(nd -> iszero(d2[position_index(L2, nd, 1)]), axis)
    return nothing
end

# The consistent state of each side: the box's derived node velocities along
# the line are the line's velocities at every copy line; across it they are
# exactly zero on the outer copy lines and the round-off inside; radially
# exactly zero on the axis.
function _consistent_state(
    @nospecialize(cp1),
    @nospecialize(cp2),
    copies,
    name,
    u1c,
    u2c,
    top,
)
    L1, L2 = cp1.def.layout, cp2.def.layout
    p = _copies(copies, n_cells(L1))
    M = n_copies(p)
    A = cp1.def.setup.reference.cross_section
    axis = _axis_nodes(cp2)
    d1 = _residual(cp1, u1c)
    θV = _θV(cp1)
    d2 = _residual(cp2, u2c)
    w2 = copy(cp2.ws.derived.w)
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, p)
    _empty_cells(name, d1, d2, L1, L2, p, top)
    _across_rows(d2, L2, p, _along(d1, d2, L1, L2, p), axis)
    along = [
        (u1c[velocity_index(L1, b)], _w(w2, _node(p, b, a), p.along)) for b = 1:(p.N+1)
        for a = 1:(M+1)
    ]
    @test _agrees("node velocity", along; floor = θV / A)
    s_w = max(maximum(q -> abs(q[1]), along), θV / A)
    across(lines) = [_w(w2, _node(p, b, a), 3 - p.along) for b = 1:(p.N+1) for a in lines]
    @test all(iszero, across((1, M + 1)))
    @test _small("node velocity across inside", across(2:M), s_w)
    @test all(nd -> iszero(_w(w2, nd, 1)), axis)
    return nothing
end

# Multipliers written level by level, the same bits in every cell of a level
# (the copies of one line cell) and off the consistent ones, and the line
# moving with the box's derived velocities on copy line 1: the multiplier rows
# are the line's balance rows, the same expression of the same velocities,
# strain rates and volumes, carrying the copy's factor `a` as the volumes do,
# and every node of a level moves with copy line 1 to round-off.
function _level_state(@nospecialize(cp1), @nospecialize(cp2), copies, name, u1, u2c, top)
    L1, L2 = cp1.def.layout, cp2.def.layout
    p = _copies(copies, n_cells(L1))
    N, M = p.N, n_copies(p)
    A = cp1.def.setup.reference.cross_section
    row_node = cp1.def.closure.row_node
    u2 = copy(u2c)
    for l = 1:N
        φ = u2c[multiplier_index(L2, _cell(p, l, 1))] * (1 + 0.2sin(l))
        for c = 1:M
            u2[multiplier_index(L2, _cell(p, l, c))] = φ
        end
    end
    d2 = _residual(cp2, u2)
    w2 = copy(cp2.ws.derived.w)
    v1 = copy(u1)
    for b = 1:(N+1)
        v1[velocity_index(L1, b)] = _w(w2, _node(p, b, 1), p.along)
    end
    d1 = _residual(cp1, v1)
    θV = _θV(cp1)
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, p)
    _empty_cells(name, d1, d2, L1, L2, p, top)
    _across_rows(d2, L2, p, _along(d1, d2, L1, L2, p), _axis_nodes(cp2))
    multiplier(l, c) = d2[multiplier_index(L2, _cell(p, l, c))] / p.a[c]
    rows = [(d1[velocity_index(L1, row_node[l])], multiplier(l, c)) for l = 1:N for c = 1:M]
    @test _agrees("multiplier against balance", rows; floor = θV)
    s_w = max(maximum(b -> abs(v1[velocity_index(L1, b)]), 1:(N+1)), θV / A)
    along(b, a) = _w(w2, _node(p, b, a), p.along)
    spread = [along(b, a) - along(b, 1) for b = 1:(N+1) for a = 1:(M+1)]
    @test _small("node velocity across a level", spread, s_w)
    return nothing
end

function _potential_start(@nospecialize(cp1), @nospecialize(cp2), copies)
    @test cp2.def.closure isa PotentialClosure
    _lifted_start(cp1, cp2, copies)
    return nothing
end

# The box under the potential closure between slip walls against the line
# under its balance rows. The closure's unknowns are one multiplier per cell
# and its node velocities are derived, so the rows are compared at two
# algebraic states: the consistent state of each side, and level-lifted
# multipliers.
function _potential_member(
    @nospecialize(cp1),
    @nospecialize(cp2),
    copies,
    states,
    top,
    energy;
    member = "potential",
)
    M = n_copies(_copies(copies, n_cells(cp1.def.layout)))
    @testset "$member, M = $M, lifted start, $energy form" begin
        _potential_start(cp1, cp2, copies)
    end
    for (name, u1) in pairs(states)
        u1c = copy(u1)
        consistent_state!(u1c, cp1.def, cp1.ws, _T_EVAL)
        u2c = _lift(u1c, cp1, cp2, copies)
        consistent_state!(u2c, cp2.def, cp2.ws, _T_EVAL)
        @testset "$member (consistent), M = $M, $name, $energy form" begin
            _consistent_state(cp1, cp2, copies, name, u1c, u2c, top)
        end
        @testset "$member (level-lifted), M = $M, $name, $energy form" begin
            _level_state(cp1, cp2, copies, name, u1, u2c, top)
        end
    end
end

function _balance_start(@nospecialize(cp1), @nospecialize(cp2), copies)
    @test cp2.def.closure isa BalanceRowClosure
    @test length(cp2.def.closure.ties) == n_cells(cp1.def.layout)
    _lifted_start(cp1, cp2, copies)
    return nothing
end

# The single column under its balance rows, on copy lines 1 and 2: the rows
# of its leading nodes (copy line 1) are the line's balance rows, carrying
# the copy's factor `a` as the volumes do; the rows of its pinned nodes are
# the line's pinned row, the node's velocity, exactly; the ties (copy line 2)
# and the rows across the line vanish on a lifted state.
function _balance_state(@nospecialize(cp1), @nospecialize(cp2), copies, name, u1, top)
    L1, L2 = cp1.def.layout, cp2.def.layout
    p = _copies(copies, n_cells(L1))
    N = p.N
    d1 = _residual(cp1, u1)
    θV = _θV(cp1)
    d2 = _residual(cp2, _lift(u1, cp1, cp2, p))
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, p)
    _empty_cells(name, d1, d2, L1, L2, p, top)
    _along(d1, d2, L1, L2, p)
    @test all(iszero, _across(d2, L2, p, 1:2))
    @test all(nd -> iszero(d2[position_index(L2, nd, 1)]), _axis_nodes(cp2))
    row(b, a) = d2[velocity_index(L2, _node(p, b, a), p.along)]
    balance = [(d1[velocity_index(L1, b)], row(b, 1) / p.a[1]) for b = 2:(N+1)]
    @test _agrees("velocity", balance; floor = θV)
    @test row(1, 1) == row(1, 2) == d1[velocity_index(L1, 1)]
    @test all(b -> iszero(row(b, 2)), 2:(N+1))
    @test all(nd -> iszero(d2[velocity_index(L2, nd, 3 - p.along)]), 1:n_nodes(L2))
    return nothing
end

function _balance_member(
    @nospecialize(cp1),
    @nospecialize(cp2),
    copies,
    states,
    top,
    energy,
)
    @testset "balance, M = 1, lifted start, $energy form" begin
        _balance_start(cp1, cp2, copies)
    end
    for (name, u1) in pairs(states)
        @testset "balance, M = 1, $name, $energy form" begin
            _balance_state(cp1, cp2, copies, name, u1, top)
        end
    end
end

# Each box cell's centroid is at the middle of its copy and at its line cell's
# centre along the line, each node at its copy line and its line node; the
# centroids to round-off of the box's extent.
function _maps(@nospecialize(cp1), @nospecialize(cp2), copies)
    _residual(cp1, cp1.u0)
    _residual(cp2, cp2.u0)
    z_c = [cp1.ws.derived.geometry.cell_center[l][1] for l = 1:n_cells(cp1.def.layout)]
    centres = cp2.ws.derived.geometry.cell_center
    z = cp1.def.setup.reference.positions
    nodes = cp2.problem.mesh.positions
    N = length(z_c)
    p = _copies(copies, N)
    M = n_copies(p)
    h = maximum(x -> maximum(abs, x), nodes)
    @test all(
        isapprox(
            centres[_cell(p, l, c)],
            _point(p, z_c[l], (p.x[c] + p.x[c+1]) / 2);
            atol = 1e-14h,
        ) for l = 1:N for c = 1:M
    )
    @test all(
        nodes[_node(p, b, a)] == _point(p, z[b], p.x[a]) for b = 1:(N+1) for a = 1:(M+1)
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
    top = _top_cell(cp1m)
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
            _balance_member(cp1m, cp2, 1, moving_states, top, energy)
        end
    end
end

# A meridian section uniform along `z` against the cylindrical line of its
# radii, to the last bit, whose measure is its unit axial length: `M` rows each
# 1 m high. Each box cell is its line cell's ring, of the line cell's volume,
# its side faces of the line's face areas and its centroid at the line cell's
# midpoint, and the faces between rows carry no flux, so a line state lifted
# copies the masses and the energy unknown into every row unchanged, in both
# forms, and the rows compare directly. The line's top, its outer face, is the
# box's `:right`; the line's bottom is the box's axis, which takes no
# condition, or on a hollow section its inner face `:left`, under the line's
# condition; the ends in `z` are adiabatic.
_rows(N, M) = Copies(N, collect(0.0:1.0:M), ones(M), 1)

# The residual-level deck's nodes as radii from the axis, or shifted off it.
_radii(shift) = [x[1] + shift for x in stretched_mesh(0.01, 8, 1.1).positions]

# On a moving mesh the line's first node is pinned and every other moves
# radially. The box pins no node on a solid section (`setup` holds the axis
# nodes' radius) and its inner face on a hollow one, and under the potential
# closure it slides along its ends in `z`.
_section_mesh(r, p) =
    box_mesh(r, p.x; coordinates = Cylindrical(), pinned = r[1] == 0 ? () : (:left,))

const _ENDS_SLIP = (:bottom => 2, :top => 2)

function _axially_uniform(energy, Ms; shift = 0.0, inner = AdiabaticBC())
    r = _radii(shift)
    line = _deck_line(line_mesh(r; coordinates = Cylindrical()); bottom = inner)
    cp1 = setup(line; energy_state = energy)
    cp1m = _moving(line; energy_state = energy)
    top = _top_cell(cp1)
    states, moving_states = _states(cp1, top), _states(cp1m, top)
    section = r[1] == 0 ? "solid" : "hollow"
    ends = (right = _top(), bottom = AdiabaticBC(), top = AdiabaticBC())
    thermal = r[1] == 0 ? ends : merge(ends, (left = inner,))
    for M in Ms
        p = _rows(length(r) - 1, M)
        box = _deck_box(_section_mesh(r, p), 1, thermal)
        cp2 = setup(box; energy_state = energy)
        @testset "cell and node maps, $section, M = $M, $energy form" begin
            _maps(cp1, cp2, p)
        end
        _fixed_member(cp1, cp2, p, states, top, energy; member = "fixed, $section")
        cp2 = _moving(box; energy_state = energy, slip = _ENDS_SLIP)
        _potential_member(
            cp1m,
            cp2,
            p,
            moving_states,
            top,
            energy;
            member = "potential, $section",
        )
    end
end

@testset "a meridian section uniform along z reproduces the cylindrical line's rows: $(energy) form" for energy in
                                                                                                         (
    :temperature,
    :enthalpy,
)
    _axially_uniform(energy, (1, 2, 4))
    _axially_uniform(
        energy,
        (1, 2);
        shift = 0.004,
        inner = ConvectiveBC(h = 15.0, T_inf = 300.0),
    )
end

# A meridian section uniform in `r` against the planar line, of the line's
# node heights to the last bit: `M` rings about the axis, unequal on purpose.
# Ring `c` between the radii `ρ_{c−1}` and `ρ_c` has top and bottom faces of
# area `a_c = π (ρ_c² − ρ_{c−1}²)` and cells of `a_c` times their line cell's
# volume, so every radial weight cancels in a temperature row, and an
# extensive unknown or row carries `a_c`. The line's top and bottom are the
# box's, its side `:right` is adiabatic.
_rings(N, ρ) = Copies(N, ρ, [π * (ρ[c+1]^2 - ρ[c]^2) for c = 1:(length(ρ)-1)], 2)

const _RING_RADII =
    (0.5 .* [0.0, 1.0], 0.5 .* [0.0, 0.6, 1.0], 0.5 .* [0.0, 0.3, 0.6, 0.8, 1.0])

# On a moving mesh the box's `:bottom` is pinned, as the line's first node is;
# under the potential closure it slides along its side, and `setup` holds the
# axis nodes' radius.
function _radially_uniform(energy)
    line = _deck_line()
    cp1 = setup(line; energy_state = energy)
    cp1m = _moving(line; energy_state = energy)
    z = cp1.def.setup.reference.positions
    top = _top_cell(cp1)
    states, moving_states = _states(cp1, top), _states(cp1m, top)
    thermal = (top = _top(), bottom = AdiabaticBC(), right = AdiabaticBC())
    for ρ in _RING_RADII
        p = _rings(length(z) - 1, ρ)
        box = _deck_box(box_mesh(ρ, z; coordinates = Cylindrical()), 2, thermal)
        cp2 = setup(box; energy_state = energy)
        @testset "cell and node maps, M = $(n_copies(p)), $energy form" begin
            _maps(cp1, cp2, p)
        end
        _fixed_member(cp1, cp2, p, states, top, energy)
        cp2 = _moving(box; energy_state = energy, slip = (:right => 1,))
        _potential_member(cp1m, cp2, p, moving_states, top, energy)
        if n_copies(p) == 1
            cp2 = _moving(box; energy_state = energy, closure = :balance)
            _balance_member(cp1m, cp2, p, moving_states, top, energy)
        end
    end
end

@testset "a meridian section of unequal rings uniform in r reproduces the line's rows: $(energy) form" for energy in
                                                                                                           (
    :temperature,
    :enthalpy,
)
    _radially_uniform(energy)
end

# A box under the material's frame against the line along one of its axes.
# The frame is aligned with the mesh (entries 0 and 1), so a face's tensor
# along its normal is the conductivity along the normal's axis in every bit
# and the box conducts in the two-point form, with no cross part, and the
# mixing fractions are every axis's: the box's rows are the line's to
# round-off.
using Pyrolysis.Kernels:
    ConductionKernel, FaceFrames, ThermalBoundaryKernel, TwoPoint, find_kernel

# The box forms each face's tensor from the frames in the two-point form: the
# conduction holds the frames with no table of held faces or mirror faces, and
# the thermal boundary reads the same frames, two-point.
function _two_point_frames(@nospecialize(cp))
    k = find_kernel(ConductionKernel, cp.def.kernels)
    @test k isa ConductionKernel{<:TwoPoint{<:FaceFrames},true,Nothing,Nothing}
    @test k.frames.frames.held === nothing
    @test find_kernel(ThermalBoundaryKernel, cp.def.kernels).frames === k.frames
    return nothing
end

# A wood conducting (0.20 + 2.5e-4 T, 0.15, 0.13) W/(m·K) along its three axes
# charring at first order to a char conducting (0.10, 0.07, 0.07), the mass
# kept, exothermic, no gas: the two anisotropies differ, so the mixed value
# along each axis changes with the conversion.
_grain_wood() = Material(
    name = :wood,
    components = (
        SolidComponent(
            :wood,
            ρ = 500.0,
            c = 1500.0,
            k = PerAxis((0.20, 2.5e-4), 0.15, 0.13),
            ε = 0.9,
        ),
        SolidComponent(
            :char,
            ρ = 150.0,
            c = 1100.0,
            k = PerAxis(0.10, 0.07, 0.07),
            ε = 0.95,
        ),
    ),
    reactions = (Reaction(:pyrolysis, 1 => 2; A = 1e10, E = 1.5e5, h = -3e5),),
)

# The residual-level deck's line of that wood along its first axis.
_grain_line() = PyrolysisProblem(
    mesh = stretched_mesh(0.01, 8, 1.1; material_axis = 1),
    material = _grain_wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = AdiabaticBC())),
    T_initial = _T,
    ξ_initial = [_ξ[1], _ξ[2]],
    tspan = (0.0, 1.0),
)

# The line's node heights `z`, to the last bit, as `M` columns, the grain along
# the columns and the second axis across them.
_grain_box(M, z) = PyrolysisProblem(
    mesh = box_mesh(collect(0.0:1.0:M), z),
    material = _grain_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _top(),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> _T(x[2]),
    ξ_initial = [x -> _ξ[1](x[2]), x -> _ξ[2](x[2])],
    tspan = (0.0, 1.0),
    orientation = grain_along(2; radial = 1),
)

# The state `mixed` with cell `k` at 150 K, below the properties' trial floor.
function _cold(@nospecialize(cp), mixed, k)
    L = cp.def.layout
    u = copy(mixed)
    m = ntuple(j -> mixed[mass_index(L, k, j)], n_components(L))
    u[energy_index(L, k)] = energy_state_value(energy_state(L), cp.def.setup, 150.0, m, k)
    return u
end

# Every row exactly zero on the line is exactly zero on the box.
function _zeros_kept(d1, d2, L1, L2, copies)
    for (kind, pairs) in _cell_kinds(d1, d2, L1, L2, copies)
        @test all(((a, b),) -> !iszero(a) || iszero(b), pairs)
    end
end

function _grain_state(@nospecialize(cp1), @nospecialize(cp2), M, name, u1, top)
    L1, L2 = cp1.def.layout, cp2.def.layout
    d1 = _residual(cp1, u1)
    d2 = _residual(cp2, _lift(u1, cp1, cp2, M))
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, L1, L2, M)
    _zeros_kept(d1, d2, L1, L2, M)
    _empty_cells(name, d1, d2, L1, L2, M, top)
    return nothing
end

function _along_grain(energy)
    cp1 = setup(_grain_line(); energy_state = energy)
    z = cp1.def.setup.reference.positions
    top = _top_cell(cp1)
    states = _states(cp1, top)
    states = merge(states, (; cold = _cold(cp1, states.mixed, n_cells(cp1.def.layout) ÷ 2)))
    for M in (1, 2, 4)
        cp2 = setup(_grain_box(M, z); energy_state = energy)
        @testset "the box forms its tensors from the frames in the two-point form, M = $M, $energy form" begin
            _two_point_frames(cp2)
        end
        @testset "cell and node maps, along the grain, M = $M, $energy form" begin
            _maps(cp1, cp2, M)
        end
        @testset "along the grain, M = $M, lifted start, $energy form" begin
            _lifted_start(cp1, cp2, M)
        end
        for (name, u1) in pairs(states)
            @testset "along the grain, M = $M, $name, $energy form" begin
                _grain_state(cp1, cp2, M, name, u1, top)
            end
        end
    end
end

@testset "a box along the material's grain reproduces the line along its first axis: $(energy) form" for energy in
                                                                                                         (
    :temperature,
    :enthalpy,
)
    _along_grain(energy)
end

# The same identity along the material's other two axes and on meridian
# sections: a box under a frame aligned with its mesh against the line of the
# same wood along the axis the box's flux runs along. The line takes the wood
# along the axis its mesh declares and the box the oriented kernels; the
# mixing fractions are every axis's, so the box's rows are the line's to
# round-off.

# The residual-level deck's line of that wood on `mesh`, which declares the
# material axis it runs along, its bottom under `bottom`.
_axis_line(mesh; bottom = AdiabaticBC()) = PyrolysisProblem(
    mesh = mesh,
    material = _grain_wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = bottom)),
    T_initial = _T,
    ξ_initial = [_ξ[1], _ξ[2]],
    tspan = (0.0, 1.0),
)

# The line's wood and graded start on a box whose axis `k` runs along the line,
# under the conditions `thermal` and the frame `orientation`.
_axis_box(mesh, k, thermal, orientation) = PyrolysisProblem(
    mesh = mesh,
    material = _grain_wood(),
    bc_set = BoundaryConditionSet(thermal = thermal),
    T_initial = x -> _T(x[k]),
    ξ_initial = [x -> _ξ[1](x[k]), x -> _ξ[2](x[k])],
    tspan = (0.0, 1.0),
    orientation = orientation,
)

_box_sides() =
    (top = _top(), bottom = AdiabaticBC(), left = AdiabaticBC(), right = AdiabaticBC())

# The boxes of 1, 2 and 4 unit columns on the line's node heights `z`.
_axis_columns(z, orientation) = [
    (M, _axis_box(box_mesh(collect(0.0:1.0:M), z), 2, _box_sides(), orientation)) for
    M in (1, 2, 4)
]

# The boxes of 1, 2 and 4 unequal rings about the axis on the line's node
# heights `z`, heated on top, their side adiabatic.
_axis_rings(z, orientation) = [
    (
        _rings(length(z) - 1, ρ),
        _axis_box(
            box_mesh(ρ, z; coordinates = Cylindrical()),
            2,
            (top = _top(), bottom = AdiabaticBC(), right = AdiabaticBC()),
            orientation,
        ),
    ) for ρ in _RING_RADII
]

# The box of `M` rows each 1 m high on the line's radii `r`, heated on its
# side, its ends in `z` adiabatic, a hollow one's inner face under `inner`.
function _axis_section(r, M, orientation, inner)
    p = _rows(length(r) - 1, M)
    ends = (right = _top(), bottom = AdiabaticBC(), top = AdiabaticBC())
    thermal = r[1] == 0 ? ends : merge(ends, (left = inner,))
    return p, _axis_box(_section_mesh(r, p), 1, thermal, orientation)
end

# The line against each box `boxes` builds on the line's node coordinates, at
# the five states and the trial states (a cell emptied, a cell at 150 K), with
# the assertions of the box along the grain.
function _axis_member(energy, member, line, boxes)
    cp1 = setup(line; energy_state = energy)
    top = _top_cell(cp1)
    states = _states(cp1, top)
    states = merge(states, (; cold = _cold(cp1, states.mixed, n_cells(cp1.def.layout) ÷ 2)))
    for (copies, box) in boxes(cp1.def.setup.reference.positions)
        cp2 = setup(box; energy_state = energy)
        M = n_copies(_copies(copies, n_cells(cp1.def.layout)))
        @testset "the box forms its tensors from the frames in the two-point form, $member, M = $M, $energy form" begin
            _two_point_frames(cp2)
        end
        @testset "cell and node maps, $member, M = $M, $energy form" begin
            _maps(cp1, cp2, copies)
        end
        @testset "$member, M = $M, lifted start, $energy form" begin
            _lifted_start(cp1, cp2, copies)
        end
        for (name, u1) in pairs(states)
            @testset "$member, M = $M, $name, $energy form" begin
                _grain_state(cp1, cp2, copies, name, u1, top)
            end
        end
    end
end

# The grain along the columns' width, the second axis along the line.
_across_grain(energy) = _axis_member(
    energy,
    "across the grain",
    _axis_line(stretched_mesh(0.01, 8, 1.1; material_axis = 2)),
    z -> _axis_columns(z, grain_along(1; radial = 2)),
)

# The grain along the section's depth, the radial axis along the columns'
# width, the third axis along the line.
_tangential(energy) = _axis_member(
    energy,
    "tangential",
    _axis_line(stretched_mesh(0.01, 8, 1.1; material_axis = 3)),
    z -> _axis_columns(z, grain_along(3; radial = 1)),
)

# The grain along the axis of revolution, the line along it: every radial
# weight cancels in a temperature row, as on the scalar kernel.
_uniform_in_r(energy) = _axis_member(
    energy,
    "rings uniform in r",
    _axis_line(stretched_mesh(0.01, 8, 1.1; material_axis = 1)),
    z -> _axis_rings(z, grain_along(2; radial = 1)),
)

# The grain along the axis of revolution, the radial axis along the
# cylindrical line, from the axis (1, 2 and 4 rows) and hollow (1 and 2 rows,
# its inner face under the film of the line's bottom).
function _uniform_along_z(energy)
    inner = ConvectiveBC(h = 15.0, T_inf = 300.0)
    for (shift, Ms) in ((0.0, (1, 2, 4)), (0.004, (1, 2)))
        r = _radii(shift)
        solid = iszero(shift)
        _axis_member(
            energy,
            "rows uniform along z, $(solid ? "solid" : "hollow")",
            _axis_line(
                line_mesh(r; coordinates = Cylindrical(), material_axis = 2);
                bottom = solid ? AdiabaticBC() : inner,
            ),
            x -> [_axis_section(x, M, grain_along(2; radial = 1), inner) for M in Ms],
        )
    end
end

@testset "a box across the grain reproduces the line along the material's second axis: $(energy) form" for energy in
                                                                                                           (
    :temperature,
    :enthalpy,
)
    _across_grain(energy)
end

@testset "a box along the tangential axis reproduces the line along the material's third axis: $(energy) form" for energy in
                                                                                                                   (
    :temperature,
    :enthalpy,
)
    _tangential(energy)
end

@testset "a meridian section under the frame uniform in r reproduces the line along the material's first axis: $(energy) form" for energy in
                                                                                                                                   (
    :temperature,
    :enthalpy,
)
    _uniform_in_r(energy)
end

@testset "a meridian section under the frame uniform along z reproduces the cylindrical line along the material's second axis: $(energy) form" for energy in
                                                                                                                                                   (
    :temperature,
    :enthalpy,
)
    _uniform_along_z(energy)
end

# Gas moving through boxes and meridian sections against their lines. A
# variant of the file's wood holds a pyrolysis gas and air in its pores and
# moves them under one of three laws; each deck exchanges gas through the
# faces its line does, and the box's other faces are adiabatic and
# impermeable, so each copy is the line. The thermal members above keep their
# material and their states.
using Pyrolysis.Kernels: GasTransportKernel, TwoPoint
using Pyrolysis.ColoredJacobian: jacobian_pattern, dense_rows

# The colours the coloured Jacobian takes on the pattern `p` of reach `reach`
# of the layout `L` on the mesh `topo`.
_colours(p, L, topo, reach) = last(
    Pyrolysis.ColoredJacobian._column_colors(
        Pyrolysis.ColoredJacobian._colored_pattern(p, dense_rows(L)),
        L,
        topo,
        reach,
    ),
)

const _GAS_LAWS = (:lumped, :darcy, :dusty)
const _EXCHANGES = (:film, :resistance, :contact)

# The wood's gas transfer coefficient `λ`, permeability `κ` and transport
# model under each law: `:lumped` the lumped law with `λ` alone, `:darcy` the
# lumped law with Darcy flow, `:dusty` the dusty-gas law.
_gas_law(law) =
    if law === :lumped
        1e-5, 0.0, LumpedTransfer()
    elseif law === :darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0,
        1e-13,
        DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end

# The file's wood and char with a gas transfer coefficient `λ` and a
# permeability `κ`, the char three times as open to transfer and ten times as
# permeable, and air beside the pyrolysis gas.
function _gas_wood(law)
    λ, κ, transport = _gas_law(law)
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = λ,
        κ = κ,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 3λ,
        κ = 10κ,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :wood,
        components = (virgin, char, gas, air),
        reactions = (rxn,),
        gas_transport = transport,
    )
end

_air() = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))

const _SHUT = (AdiabaticBC(), ImpermeableBC())

# The (thermal, mass) conditions of a line's `top` and `bottom` under each
# exchange: `:film`, air through the analogy film on top, the bottom sealed;
# `:resistance`, a hydraulic resistance to air on top (a mass flow) and an
# outward pressure gradient at the bottom; `:contact`, a mixture of the gas and
# air in direct contact on top, and at the bottom, under a convective film, a
# hydraulic resistance (a Darcy velocity) to another mixture through an
# explicit mass transfer film.
function _exchange(set)
    if set === :film
        return (top = (_top(), AmbientGasBC(_air())), bottom = _SHUT)
    elseif set === :resistance
        gradient =
            NeumannPressureBC(gradient = -1e5, T = 320.0, mole_fractions = (air = 1.0,))
        return (
            top = (_top(), ConvectivePressureBC(_air(); resistance = 5e7, flow = :mass)),
            bottom = (AdiabaticBC(), gradient),
        )
    end
    contact = GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7))
    back = GasReservoir(P = 9e4, T = 350.0, mole_fractions = (gas = 0.1, air = 0.9))
    return (
        top = (_top(), AmbientGasBC(contact; film = nothing)),
        bottom = (
            ConvectiveBC(h = 5.0, T_inf = 350.0),
            ConvectivePressureBC(
                back;
                resistance = 1e9,
                flow = :darcy_velocity,
                film = MassTransferFilm(0.02),
            ),
        ),
    )
end

# The residual-level start of the gas decks: the file's graded temperature,
# the wood, the char and the gas graded along the line, the air uniform.
const _GAS_ξ = (z -> 450.0 - 1e4 * z, z -> 15.0 + 1e3 * z, z -> 0.5 + 20.0 * z, z -> 0.4)

# A deck of the gas wood under `law` on `mesh` under the conditions `cond`
# (tag => (thermal, mass)), its start `T`, `ξ` read along the mesh's axis `k`
# (a line's own coordinate where `k` is `nothing`); `material` another wood
# moving gas under `law`, held under `orientation`.
function _gas_deck(
    mesh,
    law,
    cond;
    k = nothing,
    T = _T,
    ξ = _GAS_ξ,
    tspan = (0.0, 1.0),
    material = _gas_wood(law),
    orientation = nothing,
)
    along(f) = k === nothing ? f : x -> f(x[k])
    return PyrolysisProblem(
        mesh = mesh,
        material = material,
        bc_set = BoundaryConditionSet(thermal = map(first, cond), mass = map(last, cond)),
        T_initial = along(T),
        ξ_initial = [along(f) for f in ξ],
        tspan = tspan,
        orientation = orientation,
    )
end

# Physical and trial states of a gas line (wood, char, gas, air): its start; a
# reacting profile whose gases' ratio varies with depth (`mixed`); uniform at
# 950 K; every unknown of the start perturbed by up to a fifth; every mass and
# temperature negative, where nothing moves; and states of `mixed` that move
# gas: the gas negative in every third cell and the air in the cells after
# them, beside positive solids; near vacuum, every gas at 1e-12 of itself; a
# pressure peak of twenty times the gases in the middle; the top cell emptied
# (every mass minus a thousandth of itself); a middle cell's condensed masses
# minus a thousandth of themselves, its gases kept; cells 2 and 5 at −50 K
# and −200 K.
function _gas_states(@nospecialize(cp))
    L = cp.def.layout
    n = n_cells(L)
    s = cp.def.setup
    V = s.reference.volume
    cell(T, ξ) = begin
        u = copy(cp.u0)
        for i = 1:n
            m = ntuple(j -> ξ(i)[j] * V[i], n_components(L))
            for j in eachindex(m)
                u[mass_index(L, i, j)] = m[j]
            end
            u[energy_index(L, i)] = energy_state_value(energy_state(L), s, T(i), m, i)
        end
        u
    end
    T(i) = 450.0 + 300.0 * i / n
    ξ(i) = (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n, 0.3 + 0.2i / n, 0.6 - 0.3i / n)
    mixed = cell(T, ξ)
    gases(f) = i -> (ξ(i)[1], ξ(i)[2], f(i) .* (ξ(i)[3], ξ(i)[4])...)
    negative_gas(i) = (i % 3 == 0 ? -0.6 : 1.0, i % 3 == 1 && i > 1 ? -0.4 : 1.0)
    peak(i) = 1 + 20exp(-((i - (n + 1) / 2) / 1.5)^2)
    top = _top_cell(cp)
    emptied = copy(mixed)
    for j = 1:n_components(L)
        emptied[mass_index(L, top, j)] = -1e-3 * mixed[mass_index(L, top, j)]
    end
    mid = n ÷ 2
    solids_gone(i) = i == mid ? (-1e-3 .* ξ(i)[1:2]..., ξ(i)[3], ξ(i)[4]) : ξ(i)
    return (;
        start = copy(cp.u0),
        mixed,
        hot = cell(i -> 950.0, i -> (300.0, 40.0, 1.0, 0.1)),
        perturbed = cp.u0 .* (1 .+ 0.2 .* sin.(1:length(cp.u0))),
        negative = cell(i -> -300.0 - i, i -> (-450.0, -15.0i, -0.5, -0.1)),
        negative_gas = cell(T, gases(negative_gas)),
        vacuum = cell(T, gases(i -> (1e-12, 1e-12))),
        peak = cell(T, gases(i -> (peak(i), peak(i)))),
        emptied,
        no_condensed = cell(T, solids_gone),
        cold = cell(i -> i == 2 ? -50.0 : i == 5 ? -200.0 : T(i), ξ),
    )
end

# Both residuals finite, and the box's rows the line's per row kind.
function _gas_state(@nospecialize(cp1), @nospecialize(cp2), copies, u1)
    d1 = _residual(cp1, u1)
    d2 = _residual(cp2, _lift(u1, cp1, cp2, copies))
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, cp1.def.layout, cp2.def.layout, copies)
    return nothing
end

_moves_gas(@nospecialize(cp)) =
    @test find_kernel(GasTransportKernel, cp.def.kernels) isa GasTransportKernel

function _gas_member(@nospecialize(cp1), @nospecialize(cp2), copies, states, member)
    @testset "$member, the box moves gas" begin
        _moves_gas(cp2)
    end
    for (name, u1) in pairs(states)
        @testset "$member, $name" begin
            _gas_state(cp1, cp2, copies, u1)
        end
    end
end

# Under the dusty-gas law the top cell of `emptied` holds no condensed matter
# beside a cell that conducts gas, so the interface solve of the face between
# them is closed on one side: box and line evaluate there and agree (the
# member's `emptied` testset), and the box's dense Jacobian is finite with no
# entry outside its pattern.
function _closed_half(@nospecialize(cp1), @nospecialize(cp2), copies, u1)
    Jd = dense_jacobian(cp2.def, cp2.ws, _lift(u1, cp1, cp2, copies), _T_EVAL)
    @test all(isfinite, Jd)
    @test isempty(missing_entries(Jd, cp2.jacobian.pattern))
    return nothing
end

function _closed_half_member(@nospecialize(cp1), @nospecialize(cp2), copies, u1, member)
    @testset "$member, emptied, the box's Jacobian" begin
        _closed_half(cp1, cp2, copies, u1)
    end
end

# The residual-level deck's line of the gas wood under the exchange `set`.
_gas_line(law, set, energy) = setup(
    _gas_deck(stretched_mesh(0.01, 8, 1.1), law, _exchange(set));
    energy_state = energy,
)

# The colours of a box of 1, 2 and 4 unit columns of four components: the
# rows of a K-orthogonal box reach its face neighbours alone (the two-point
# form), where the pattern of reach 2 would take 25, 40 and 60. Four columns
# take the tiling of their lattice, five cells' blocks; one and two columns,
# and every box at reach 2, are too narrow for it and take the greedy colours.
const _COLUMN_COLOURS = Dict(1 => (15, 25), 2 => (20, 40), 4 => (25, 60))

function _column_pattern(@nospecialize(cp), M)
    two_point, reach_2 = _COLUMN_COLOURS[M]
    L, topo = cp.def.layout, cp.def.setup.topology
    pattern(r) = jacobian_pattern(L, topo; closure = cp.def.closure, reach = r)
    @test find_kernel(ConductionKernel, cp.def.kernels) isa ConductionKernel{<:TwoPoint}
    @test cp.jacobian.pattern == pattern(1)
    @test cp.jacobian.n_colors == two_point
    @test _colours(pattern(2), L, topo, 2) == reach_2
    return nothing
end

# Boxes of 1, 2 and 4 unit columns on the line's node heights.
function _gas_columns(law, energy, set)
    cp1 = _gas_line(law, set, energy)
    z = cp1.def.setup.reference.positions
    states = _gas_states(cp1)
    sides = merge(_exchange(set), (left = _SHUT, right = _SHUT))
    for M in (1, 2, 4)
        box = _gas_deck(box_mesh(collect(0.0:1.0:M), z), law, sides; k = 2)
        cp2 = setup(box; energy_state = energy)
        member = "columns, M = $M, $law, $set, $energy form"
        @testset "$member, the two-point pattern and its colours" begin
            _column_pattern(cp2, M)
        end
        _gas_member(cp1, cp2, M, states, member)
        law === :dusty && _closed_half_member(cp1, cp2, M, states.emptied, member)
    end
end

# A meridian section uniform along `z` against the cylindrical line of its
# radii, `M` rows each 1 m high, from the axis and hollow: the line's top is
# the section's outer face `:right`, a hollow section's inner face `:left`
# takes the line's bottom, the ends in `z` are adiabatic and impermeable.
function _gas_along_z(law, energy, set)
    cond = _exchange(set)
    for (shift, Ms) in ((0.0, (1, 2, 4)), (0.004, (1, 2)))
        r = _radii(shift)
        solid = iszero(shift)
        line = _gas_deck(
            line_mesh(r; coordinates = Cylindrical()),
            law,
            solid ? (top = cond.top, bottom = _SHUT) : cond,
        )
        cp1 = setup(line; energy_state = energy)
        states = _gas_states(cp1)
        ends = (right = cond.top, bottom = _SHUT, top = _SHUT)
        sides = solid ? ends : merge(ends, (left = cond.bottom,))
        section = solid ? "solid" : "hollow"
        for M in Ms
            p = _rows(length(r) - 1, M)
            box =
                _gas_deck(box_mesh(r, p.x; coordinates = Cylindrical()), law, sides; k = 1)
            cp2 = setup(box; energy_state = energy)
            member = "rows uniform along z, $section, M = $M, $law, $set, $energy form"
            _gas_member(cp1, cp2, p, states, member)
        end
    end
end

# A meridian section uniform in `r` against the planar line, of the line's
# node heights: the file's unequal rings about the axis, and a hollow set,
# their side (and inner face) adiabatic and impermeable.
const _GAS_RINGS = (_RING_RADII..., [0.1, 0.3, 0.5])

function _gas_in_r(law, energy, set)
    cp1 = _gas_line(law, set, energy)
    z = cp1.def.setup.reference.positions
    states = _gas_states(cp1)
    for ρ in _GAS_RINGS
        p = _rings(length(z) - 1, ρ)
        hollow = ρ[1] > 0
        sides = merge(_exchange(set), (right = _SHUT,), hollow ? (left = _SHUT,) : (;))
        box = _gas_deck(box_mesh(ρ, z; coordinates = Cylindrical()), law, sides; k = 2)
        cp2 = setup(box; energy_state = energy)
        section = hollow ? "hollow" : "solid"
        member = "rings uniform in r, $section, M = $(n_copies(p)), $law, $set, $energy form"
        _gas_member(cp1, cp2, p, states, member)
    end
end

# A box of `M × L` unit columns of hexahedra on the line's node heights, its
# four sides adiabatic and impermeable. Its cells are numbered along the first
# axis fastest, then the second, then the line's, so the copy `c` of line cell
# `l` is cell `c + (l − 1) M L`: the box of `M L` unit columns of the maps
# above.
function _gas_hexahedra(law, energy, set)
    cp1 = _gas_line(law, set, energy)
    z = cp1.def.setup.reference.positions
    states = _gas_states(cp1)
    sides =
        merge(_exchange(set), (left = _SHUT, right = _SHUT, front = _SHUT, back = _SHUT))
    for (M, L) in ((1, 1), (2, 1), (2, 3))
        mesh = box_mesh(collect(0.0:1.0:M), collect(0.0:1.0:L), z)
        cp2 = setup(_gas_deck(mesh, law, sides; k = 3); energy_state = energy)
        member = "hexahedra, $M × $L columns, $law, $set, $energy form"
        _gas_member(cp1, cp2, M * L, states, member)
    end
end

@testset "a box of M columns moving gas reproduces the line's rows: $(energy) form" for energy in
                                                                                        (
    :temperature,
    :enthalpy,
)
    for law in _GAS_LAWS, set in _EXCHANGES
        _gas_columns(law, energy, set)
    end
end

@testset "a meridian section uniform along z moving gas reproduces the cylindrical line's rows: $(energy) form" for energy in
                                                                                                                    (
    :temperature,
    :enthalpy,
)
    for law in _GAS_LAWS, set in _EXCHANGES
        _gas_along_z(law, energy, set)
    end
end

@testset "a meridian section uniform in r moving gas reproduces the line's rows: $(energy) form" for energy in
                                                                                                     (
    :temperature,
    :enthalpy,
)
    for law in _GAS_LAWS, set in _EXCHANGES
        _gas_in_r(law, energy, set)
    end
end

@testset "a box of hexahedra moving gas reproduces the line's rows: $(energy) form" for energy in
                                                                                        (
    :temperature,
    :enthalpy,
)
    for law in _GAS_LAWS, set in _EXCHANGES
        _gas_hexahedra(law, energy, set)
    end
end

# Gas moving under the material's frames. A variant of the gas wood conducts,
# transfers gas and lets it through per material axis, the ratios between axes
# up to a thousand and the two solids' anisotropies differing, so the
# conductivity and the transport laws each form three groups of axes. The box
# holds it under a uniform frame that lays material axis `a` along the line's
# direction and the other two across it, and the line is the same wood along
# `a`: every face's normal lies along one material axis, so each side's
# coefficient along it is that axis's value with no cross part, and the box's
# rows are the line's to round-off.
using Pyrolysis.Physics: TransportFailure

# `v` times the ratios `r` along the three axes; a zero is the same along each.
_per_axis(v, r) = iszero(v) ? v : PerAxis((v .* r)...)

function _axis_gas_wood(law)
    λ, κ, transport = _gas_law(law)
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = _per_axis(λ, (100.0, 1.0, 2.0)),
        κ = _per_axis(κ, (1e3, 1.0, 3.0)),
        ρ = 500.0,
        c = 1500.0,
        k = PerAxis((0.20, 2.5e-4), 0.15, 0.12),
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = _per_axis(3λ, (20.0, 1.0, 1.5)),
        κ = _per_axis(10κ, (30.0, 1.0, 2.0)),
        ρ = 150.0,
        c = 1100.0,
        k = PerAxis(0.12, 0.08, 0.07),
        ε = 0.95,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :wood,
        components = (virgin, char, gas, air),
        reactions = (rxn,),
        gas_transport = transport,
    )
end

# The uniform frame that lays material axis `a` along coordinate `k` of a mesh
# of two dimensions, the other two along its other coordinate and the
# direction it does not resolve; on hexahedra, along the third coordinate.
_lay(a, k) =
    a == 1 ? grain_along(k; radial = 3 - k) :
    a == 2 ? grain_along(3 - k; radial = k) : grain_along(3 - k; radial = 3)

_lay_hexahedra(a) =
    a == 1 ? grain_along(3; radial = 1) :
    a == 2 ? grain_along(1; radial = 3) : grain_along(1; radial = 2)

# The residual-level deck's line of the per-axis wood along axis `a` under the
# exchange `set`.
_axis_gas_line(law, set, energy, a) = setup(
    _gas_deck(
        stretched_mesh(0.01, 8, 1.1; material_axis = a),
        law,
        _exchange(set);
        material = _axis_gas_wood(law),
    );
    energy_state = energy,
)

# The per-axis wood on `mesh` under `cond` and the frame `orientation`, its
# start read along the mesh's axis `k`.
_axis_gas_box(mesh, law, cond, k, orientation, energy) = setup(
    _gas_deck(mesh, law, cond; k, material = _axis_gas_wood(law), orientation);
    energy_state = energy,
)

# The residual at `u`, or the `TransportFailure` its evaluation ends in.
function _evaluated(@nospecialize(cp), u)
    try
        return _residual(cp, u)
    catch e
        e isa TransportFailure || rethrow()
        return e
    end
end

# A `TransportFailure` (an interface or surface solve finding no step) is how a
# residual tells the integrator to reject a step. Where the line's and the
# box's evaluations both end in one, for the same reason, there are no rows
# to compare; where one side's alone does, the box is not the line.
function _axis_gas_state(@nospecialize(cp1), @nospecialize(cp2), copies, u1)
    d1 = _evaluated(cp1, u1)
    d2 = _evaluated(cp2, _lift(u1, cp1, cp2, copies))
    if d1 isa TransportFailure && d2 isa TransportFailure
        @test d1.reason === d2.reason
        return nothing
    end
    @test d1 isa Vector && d2 isa Vector
    (d1 isa Vector && d2 isa Vector) || return nothing
    @test all(isfinite, d1) && all(isfinite, d2)
    _cells_agree(d1, d2, cp1.def.layout, cp2.def.layout, copies)
    return nothing
end

# The members where the gas transport's local solve stops above its tolerance
# on one side alone at some state (a `TransportFailure` of reason
# `:interface_line_search` at a residual of 2e-12 to 3e-11 on line or box,
# where the other side evaluates): under Darcy flow and the dusty-gas law, the
# hydraulic resistance along the first axis, across which the wood is a
# thousand times as permeable, and the gas in direct contact along the third.
# Which side's solve stops is decided by the last bits of the state, so these
# members are not compared.
const _AXIS_GAS_STALLED = ((:resistance, 1), (:contact, 3))

_axis_gas_compared(law, set, a) = law === :lumped || (set, a) ∉ _AXIS_GAS_STALLED

# The box moves gas, its gas kernel under the frames, its conduction and
# thermal boundary forming each face's tensor from them in the two-point form.
function _under_frames(@nospecialize(cp))
    _moves_gas(cp)
    @test find_kernel(GasTransportKernel, cp.def.kernels).frames isa FaceFrames
    _two_point_frames(cp)
    return nothing
end

function _axis_gas_member(@nospecialize(cp1), @nospecialize(cp2), copies, states, member)
    @testset "$member, the box moves gas under the frames" begin
        _under_frames(cp2)
    end
    for (name, u1) in pairs(states)
        @testset "$member, $name" begin
            _axis_gas_state(cp1, cp2, copies, u1)
        end
    end
end

# Boxes of 1, 2 and 4 unit columns on the line's node heights, the frame
# laying axis `a` along the columns.
function _axis_gas_columns(law, energy, set, a)
    cp1 = _axis_gas_line(law, set, energy, a)
    z = cp1.def.setup.reference.positions
    states = _gas_states(cp1)
    sides = merge(_exchange(set), (left = _SHUT, right = _SHUT))
    for M in (1, 2, 4)
        mesh = box_mesh(collect(0.0:1.0:M), z)
        cp2 = _axis_gas_box(mesh, law, sides, 2, _lay(a, 2), energy)
        member = "columns, axis $a, M = $M, $law, $set, $energy form"
        _axis_gas_member(cp1, cp2, M, states, member)
    end
end

# A meridian section of 2 rows uniform along `z`, from the axis and hollow,
# against the cylindrical line of its radii along axis `a`, the frame laying
# `a` along `r`; the faces as in the section without frames.
function _axis_gas_along_z(law, energy, set, a)
    cond = _exchange(set)
    for shift in (0.0, 0.004)
        r = _radii(shift)
        solid = iszero(shift)
        line = _gas_deck(
            line_mesh(r; coordinates = Cylindrical(), material_axis = a),
            law,
            solid ? (top = cond.top, bottom = _SHUT) : cond;
            material = _axis_gas_wood(law),
        )
        cp1 = setup(line; energy_state = energy)
        states = _gas_states(cp1)
        ends = (right = cond.top, bottom = _SHUT, top = _SHUT)
        sides = solid ? ends : merge(ends, (left = cond.bottom,))
        p = _rows(length(r) - 1, 2)
        mesh = box_mesh(r, p.x; coordinates = Cylindrical())
        cp2 = _axis_gas_box(mesh, law, sides, 1, _lay(a, 1), energy)
        section = solid ? "solid" : "hollow"
        member = "rows uniform along z, $section, axis $a, M = 2, $law, $set, $energy form"
        _axis_gas_member(cp1, cp2, p, states, member)
    end
end

# A meridian section uniform in `r` against the planar line along axis `a`,
# the frame laying `a` along `z`: 2 unequal rings about the axis and the
# hollow set, their side (and inner face) adiabatic and impermeable.
function _axis_gas_in_r(law, energy, set, a)
    cp1 = _axis_gas_line(law, set, energy, a)
    z = cp1.def.setup.reference.positions
    states = _gas_states(cp1)
    for ρ in (_RING_RADII[2], _GAS_RINGS[end])
        p = _rings(length(z) - 1, ρ)
        hollow = ρ[1] > 0
        sides = merge(_exchange(set), (right = _SHUT,), hollow ? (left = _SHUT,) : (;))
        mesh = box_mesh(ρ, z; coordinates = Cylindrical())
        cp2 = _axis_gas_box(mesh, law, sides, 2, _lay(a, 2), energy)
        section = hollow ? "hollow" : "solid"
        member = "rings uniform in r, $section, axis $a, M = $(n_copies(p)), $law, $set, $energy form"
        _axis_gas_member(cp1, cp2, p, states, member)
    end
end

# Boxes of 2 × 1 and 2 × 3 unit columns of hexahedra against the line along
# axis `a`, the frame laying `a` along the line's direction.
function _axis_gas_hexahedra(law, energy, set, a)
    cp1 = _axis_gas_line(law, set, energy, a)
    z = cp1.def.setup.reference.positions
    states = _gas_states(cp1)
    sides =
        merge(_exchange(set), (left = _SHUT, right = _SHUT, front = _SHUT, back = _SHUT))
    for (M, L) in ((2, 1), (2, 3))
        mesh = box_mesh(collect(0.0:1.0:M), collect(0.0:1.0:L), z)
        cp2 = _axis_gas_box(mesh, law, sides, 3, _lay_hexahedra(a), energy)
        member = "hexahedra, $M × $L columns, axis $a, $law, $set, $energy form"
        _axis_gas_member(cp1, cp2, M * L, states, member)
    end
end

@testset "a box of M columns under the material's frame moving gas reproduces the line along each axis: $(energy) form" for energy in
                                                                                                                            (
    :temperature,
    :enthalpy,
)
    for law in _GAS_LAWS, set in _EXCHANGES, a = 1:3
        _axis_gas_compared(law, set, a) || continue
        _axis_gas_columns(law, energy, set, a)
    end
end

@testset "a meridian section under the material's frame uniform along z moving gas reproduces the cylindrical line along each axis: $(energy) form" for energy in
                                                                                                                                                        (
    :temperature,
    :enthalpy,
)
    for law in _GAS_LAWS, set in _EXCHANGES, a = 1:3
        _axis_gas_compared(law, set, a) || continue
        _axis_gas_along_z(law, energy, set, a)
    end
end

@testset "a meridian section under the material's frame uniform in r moving gas reproduces the line along each axis: $(energy) form" for energy in
                                                                                                                                         (
    :temperature,
    :enthalpy,
)
    for law in _GAS_LAWS, set in _EXCHANGES, a = 1:3
        _axis_gas_compared(law, set, a) || continue
        _axis_gas_in_r(law, energy, set, a)
    end
end

@testset "a box of hexahedra under the material's frame moving gas reproduces the line along each axis: $(energy) form" for energy in
                                                                                                                            (
    :temperature,
    :enthalpy,
)
    for law in _GAS_LAWS, set in _EXCHANGES, a = 1:3
        _axis_gas_compared(law, set, a) || continue
        _axis_gas_hexahedra(law, energy, set, a)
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

_integrated_line(mesh = uniform_mesh(0.01, _N)) = PyrolysisProblem(
    mesh = mesh,
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = AdiabaticBC())),
    T_initial = z -> 300.0,
    ξ_initial = [z -> 450.0, z -> 15.0, z -> 0.5],
    tspan = (0.0, 60.0),
)

# The line's material and start on a box, under the conditions `thermal`.
_integrated_box(mesh, thermal) = PyrolysisProblem(
    mesh = mesh,
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = thermal),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 60.0),
)

_integrated_box(M::Integer) = _integrated_box(
    box_mesh(collect(0.0:1.0:M), collect(range(0.0, 0.01; length = _N + 1))),
    (top = _top(), bottom = AdiabaticBC(), left = AdiabaticBC(), right = AdiabaticBC()),
)

# The boxes of 1, 2 and 4 columns, each with its copies' description.
_columns() = [(M, _integrated_box(M)) for M in (1, 2, 4)]

# A solid cylinder of radius 1 cm in twenty equal rings, heated on its outer
# face, and the box of `M` rows each 1 m high on its radii, its side heated
# and its ends in `z` adiabatic; the box's surface series is its side and its
# back series the axis.
_cylinder() = _integrated_line(uniform_mesh(0.01, _N; coordinates = Cylindrical()))

function _rows_box(M)
    r = [x[1] for x in uniform_mesh(0.01, _N; coordinates = Cylindrical()).positions]
    p = _rows(_N, M)
    ends = (right = _top(), bottom = AdiabaticBC(), top = AdiabaticBC())
    return p, _integrated_box(_section_mesh(r, p), ends)
end

const _AXIS_SERIES = (surface = :right, back = :axis)

# The box of the rings of radii `ρ` about the axis on the planar line's node
# heights, heated on top, its side adiabatic.
function _rings_box(ρ)
    z = [x[1] for x in uniform_mesh(0.01, _N).positions]
    sides = (top = _top(), bottom = AdiabaticBC(), right = AdiabaticBC())
    mesh = box_mesh(ρ, z; coordinates = Cylindrical())
    return _rings(_N, ρ), _integrated_box(mesh, sides)
end

_solved(problem; kwargs...) = solve(problem; saveat = _SAVEAT, kwargs...)

_counts(@nospecialize(s)) = (s.statistics.accepted, s.statistics.rejected)

# The largest differences of the box from the line over the output times:
# every cell temperature, the spread of a level across the copies, each
# solution's surface and back temperatures, the inventories over the copies'
# total factor relative to the line's, and on a moving mesh the line's last
# node on every copy line.
function _differences(@nospecialize(line), @nospecialize(box), copies)
    p = _copies(copies, _N)
    M = n_copies(p)
    T, spread, top = 0.0, 0.0, 0.0
    for k in eachindex(box.t)
        snap = snapshot(box, k)
        for l = 1:_N, c = 1:M
            T = max(T, abs(snap.T[_cell(p, l, c)] - line.T[l, k]))
            spread = max(spread, abs(snap.T[_cell(p, l, c)] - snap.T[_cell(p, l, 1)]))
        end
        isempty(line.z) && continue
        for a = 1:(M+1)
            top = max(top, abs(snap.x[_node(p, _N + 1, a)][p.along] - line.z[end, k]))
        end
    end
    relative(a, b) = maximum(abs.(a ./ sum(p.a) .- b) ./ abs.(b))
    return (;
        T,
        spread,
        top,
        surface = maximum(abs, box.surface_T .- line.surface_T),
        back = maximum(abs, box.boundary_T[box.back] .- line.boundary_T[line.back]),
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
    @test d.surface <= 1e-8 && d.back <= 1e-8
    @test d.mass <= 1e-12 && d.energy <= 1e-12
    return nothing
end

# The first step is 0.1 s on both sides. At the default first step of 1e-4 s
# from a uniform start the first error estimate is round-off, and the next
# step amplifies it to the size of the tolerance, so two problems that differ
# only in the last bits of their arithmetic take different steps. Step times
# are not compared: at a relative tolerance of 1e-8 they differ by about 2e-6
# relative, with the same counts. `boxes` holds each box with its copies'
# description, `series` the box's surface and back tags.
function _fixed_first_step(
    energy,
    reltol;
    line = _integrated_line(),
    boxes = _columns(),
    member = "fixed",
    series = (;),
)
    l = _solved(line; energy_state = energy, reltol, dt = 0.1)
    for (copies, problem) in boxes
        box = _solved(problem; energy_state = energy, reltol, dt = 0.1, series...)
        M = n_copies(_copies(copies, _N))
        @testset "$member, M = $M, first step 0.1 s, reltol $reltol, $energy form" begin
            _strict(l, box, copies)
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

function _default_first_step(
    energy,
    reltol;
    line = _integrated_line(),
    boxes = _columns(),
    member = "fixed",
    series = (;),
)
    l = _solved(line; energy_state = energy, reltol)
    for (copies, problem) in boxes
        box = _solved(problem; energy_state = energy, reltol, series...)
        M = n_copies(_copies(copies, _N))
        @testset "$member, M = $M, default first step, reltol $reltol, $energy form" begin
            _default(l, box, copies, reltol)
        end
    end
end

# A moving box against the line under its balance rows: the box's error
# norms average over rows the line does not have, so the steps differ and the
# difference is the integrators' error, falling with the tolerance.
function _falls(@nospecialize(lines), @nospecialize(boxes), copies, member)
    M = n_copies(_copies(copies, _N))
    @info "steps of the line and the box ($member, M = $M), reltol 1e-6 and 1e-8" line =
        _counts.(lines) box = _counts.(boxes)
    @test all(s -> s.retcode === :Success, (lines..., boxes...))
    @test all(k -> snapshot_times(boxes[k]) == boxes[k].t == lines[k].t, 1:2)
    coarse = _differences(lines[1], boxes[1], copies)
    fine = _differences(lines[2], boxes[2], copies)
    @test coarse.T <= 3e-5 && fine.T <= 1e-6
    @test fine.T <= coarse.T / 10
    @test coarse.top <= 1e-10 && fine.top <= coarse.top / 10
    @test coarse.spread <= 1e-10 && fine.spread <= 1e-10
    @test all(b -> b.statistics.largest_constraint_residual <= 1, boxes)
    return nothing
end

# Both sides moving from a first step of 0.1 s, at relative tolerances of 1e-6
# and 1e-8.
function _moving_solves(problem, energy; kwargs...)
    solved(reltol) =
        _solved(problem; energy_state = energy, reltol, dt = 0.1, use_ale = true, kwargs...)
    return [solved(reltol) for reltol in (1e-6, 1e-8)]
end

function _moving_members(energy)
    lines = _moving_solves(_integrated_line(), energy)
    for M in (1, 2, 4)
        boxes = _moving_solves(_integrated_box(M), energy; slip = _SLIP)
        @testset "potential, M = $M, after integration, $energy form" begin
            _falls(lines, boxes, M, "potential")
        end
    end
    boxes = _moving_solves(_integrated_box(1), energy; closure = :balance)
    @testset "balance, M = 1, after integration, $energy form" begin
        _falls(lines, boxes, 1, "balance")
    end
end

# A solid cylinder of radius 1 cm in twenty equal rings, heated on its outer
# face, under its balance rows, against the box of `M` rows each 1 m high
# under the potential closure: its surface is its side and its back the axis.
function _axially_uniform_moving(energy)
    lines = _moving_solves(_cylinder(), energy)
    for M in (1, 2)
        p, box = _rows_box(M)
        boxes = _moving_solves(box, energy; slip = _ENDS_SLIP, _AXIS_SERIES...)
        @testset "potential, solid, M = $M, after integration, $energy form" begin
            _falls(lines, boxes, p, "potential, solid")
        end
    end
end

# The planar column against the box of `M` unequal rings about the axis on
# its node heights, under the potential closure: the box slides along its
# side, its `:bottom` pinned as the line's first node is.
function _radially_uniform_moving(energy)
    lines = _moving_solves(_integrated_line(), energy)
    for ρ in _RING_RADII[1:2]
        p, box = _rings_box(ρ)
        boxes = _moving_solves(box, energy; slip = (:right => 1,))
        @testset "potential, M = $(n_copies(p)), after integration, $energy form" begin
            _falls(lines, boxes, p, "potential")
        end
    end
end

# The planar column against the box of one ring about the axis on its node
# heights, both under their balance rows: the ring is a single column of
# cells, its `:bottom` pinned as the line's first node is.
function _radially_uniform_balance(energy)
    lines = _moving_solves(_integrated_line(), energy)
    p, box = _rings_box(_RING_RADII[1])
    boxes = _moving_solves(box, energy; closure = :balance)
    @testset "balance, one ring, after integration, $energy form" begin
        _falls(lines, boxes, p, "balance, one ring")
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
    @testset "a meridian section reproduces the moving line after integration: $(energy) form" for energy in
                                                                                                   (
        :temperature,
        :enthalpy,
    )
        _axially_uniform_moving(energy)
        _radially_uniform_moving(energy)
        _radially_uniform_balance(energy)
    end
end

# Both identities on fixed meridian sections: the solid cylinder against the
# boxes of 1, 2 and 4 rows, read with the box's side as the surface and its
# axis as the back, and the planar line against the boxes of unequal rings,
# each held to the line's steps and temperatures from a first step of 0.1 s
# and to the columns' tolerance statement from the default first step, inside
# which the sections' largest differences sit (counts by at most 4, the
# temperatures 44 times the tolerance at 1e-6 and 140 times at 1e-8, both on
# the rings in the inventory form).
if !_fast()
    @testset "a fixed meridian section reproduces the line after integration: $(energy) form" for energy in
                                                                                                  (
        :temperature,
        :enthalpy,
    )
        solid = (
            line = _cylinder(),
            boxes = [_rows_box(M) for M in (1, 2, 4)],
            member = "fixed, solid",
            series = _AXIS_SERIES,
        )
        rings = (boxes = [_rings_box(ρ) for ρ in _RING_RADII], member = "fixed, rings")
        for reltol in (1e-6, 1e-8), section in (solid, rings)
            _fixed_first_step(energy, reltol; section...)
            _default_first_step(energy, reltol; section...)
        end
    end
end

# The boxes under the material's frame against the line along the axis their
# flux runs along, after integration: a uniform 1 cm column of twenty cells of
# the grain wood from 300 K under the same heating and its boxes on the
# column's node coordinates, both fixed, from a first step of 0.1 s, held to
# the line's steps and temperatures (`_strict`) at outputs every 5 s. Each run
# ends once its top cell has charred: 40 s along the first axis, 20 s along
# the second and the third. Run longer, the two still take the same steps, but
# round-off is amplified each time the reaction front passes a further cell,
# on the scalar kernel as on this one, and an output time samples a train of
# spikes that passes the bound.
_axis_column(mesh, tend; bottom = AdiabaticBC()) = PyrolysisProblem(
    mesh = mesh,
    material = _grain_wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = bottom)),
    T_initial = z -> 300.0,
    ξ_initial = [z -> 450.0, z -> 15.0],
    tspan = (0.0, tend),
)

_axis_column_box(mesh, thermal, orientation, tend) = PyrolysisProblem(
    mesh = mesh,
    material = _grain_wood(),
    bc_set = BoundaryConditionSet(thermal = thermal),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, tend),
    orientation = orientation,
)

# The line and each box `(copies, problem, series)` from the same first step,
# the box's surface and back series read from the tags `series`.
function _axis_first_step(energy, reltol, member, line, boxes)
    saveat = collect(0.0:5.0:line.tspan[2])
    l = solve(line; energy_state = energy, reltol, dt = 0.1, saveat)
    for (copies, problem, series) in boxes
        box = solve(problem; energy_state = energy, reltol, dt = 0.1, saveat, series...)
        M = n_copies(_copies(copies, _N))
        @testset "$member, M = $M, after integration, reltol $reltol, $energy form" begin
            _strict(l, box, copies)
        end
    end
end

# The planar boxes of 1, 2 and 4 columns along the grain, across it and along
# the tangential axis.
function _columns_after_integration(energy, reltol)
    z = [x[1] for x in uniform_mesh(0.01, _N).positions]
    for (member, axis, orientation, tend) in (
        ("along the grain", 1, grain_along(2; radial = 1), 40.0),
        ("across the grain", 2, grain_along(1; radial = 2), 20.0),
        ("tangential", 3, grain_along(3; radial = 1), 20.0),
    )
        box(M) = _axis_column_box(
            box_mesh(collect(0.0:1.0:M), z),
            _box_sides(),
            orientation,
            tend,
        )
        line = _axis_column(line_mesh(z; material_axis = axis), tend)
        _axis_first_step(
            energy,
            reltol,
            member,
            line,
            [(M, box(M), (;)) for M in (1, 2, 4)],
        )
    end
end

# The meridian sections, the grain along the axis of revolution: 1, 2 and 4
# unequal rings about the axis uniform in `r` against the planar line along
# the grain; and rows uniform along `z` against the cylindrical line along the
# radial axis, from the axis (1, 2 and 4 rows, the back series the axis) and
# hollow (1 and 2 rows, the back series its inner face, under the film of the
# line's bottom).
function _sections_after_integration(energy, reltol)
    o = grain_along(2; radial = 1)
    z = [x[1] for x in uniform_mesh(0.01, _N).positions]
    sides = (top = _top(), bottom = AdiabaticBC(), right = AdiabaticBC())
    ring(ρ) = _axis_column_box(box_mesh(ρ, z; coordinates = Cylindrical()), sides, o, 40.0)
    line = _axis_column(line_mesh(z; material_axis = 1), 40.0)
    rings = [(_rings(_N, ρ), ring(ρ), (;)) for ρ in _RING_RADII]
    _axis_first_step(energy, reltol, "rings uniform in r", line, rings)
    r0 = [x[1] for x in uniform_mesh(0.01, _N; coordinates = Cylindrical()).positions]
    inner = ConvectiveBC(h = 15.0, T_inf = 300.0)
    ends = (right = _top(), bottom = AdiabaticBC(), top = AdiabaticBC())
    for (shift, Ms) in ((0.0, (1, 2, 4)), (0.004, (1, 2)))
        r = r0 .+ shift
        solid = iszero(shift)
        thermal = solid ? ends : merge(ends, (left = inner,))
        series = solid ? _AXIS_SERIES : (surface = :right, back = :left)
        row(p) = _axis_column_box(_section_mesh(r, p), thermal, o, 20.0)
        rows = [(_rows(_N, M), row(_rows(_N, M)), series) for M in Ms]
        line = _axis_column(
            line_mesh(r; coordinates = Cylindrical(), material_axis = 2),
            20.0;
            bottom = solid ? AdiabaticBC() : inner,
        )
        member = "rows uniform along z, $(solid ? "solid" : "hollow")"
        _axis_first_step(energy, reltol, member, line, rows)
    end
end

if !_fast()
    @testset "a box of columns under the material's frame reproduces the line along the axis of its flux after integration: $(energy) form" for energy in
                                                                                                                                                (
        :temperature,
        :enthalpy,
    )
        for reltol in (1e-6, 1e-8)
            _columns_after_integration(energy, reltol)
        end
    end
    @testset "a meridian section under the material's frame reproduces the line along the axis of its flux after integration: $(energy) form" for energy in
                                                                                                                                                  (
        :temperature,
        :enthalpy,
    )
        for reltol in (1e-6, 1e-8)
            _sections_after_integration(energy, reltol)
        end
    end
end

# Gas moving, after integration: a uniform 1 cm column of twenty cells of the
# gas wood from 300 K under the file's heating, exchanging gas with air
# through the analogy film on its heated face, its back sealed, for 30 s; on
# its node heights the boxes of 2 and 4 unit columns and the section of 2
# unequal rings about the axis; and the solid cylinder of radius 1 cm in twenty
# equal rings, heated and exchanging on its outer face, against the section
# of 2 rows each 1 m high, its ends sealed, read with its side as the surface
# and its axis as the back. Both sides from a first step of 0.1 s at a
# relative tolerance of 1e-6. The wood starts without char or pyrolysis gas,
# its pores (two thirds of its volume) full of air at 1.01 times the
# reservoir's pressure: at the reservoir's pressure the start is a knife-edge,
# where the last bit of the node under the heated face decides the sign of
# the first pressure difference there and so the first steps.
const _GAS_TIMES = collect(0.0:3.0:30.0)
const _ξ_AIR = 1.01 * 101325.0 * 0.029 / (8.31446261815324 * 300.0) * (1 - 500.0 / 1500.0)
const _GAS_START = (z -> 500.0, z -> 0.0, z -> 0.0, z -> _ξ_AIR)

_exposed() = (_top(), AmbientGasBC(_air()))

_gas_solve_deck(mesh, law, cond; k = nothing, kwargs...) = _gas_deck(
    mesh,
    law,
    cond;
    k,
    T = z -> 300.0,
    ξ = _GAS_START,
    tspan = (0.0, 30.0),
    kwargs...,
)

# Each line with its boxes: (name, copies, problem, the box's exposed tag, its
# surface and back series).
function _gas_pairs(law)
    z = [x[1] for x in uniform_mesh(0.01, _N).positions]
    planar =
        _gas_solve_deck(uniform_mesh(0.01, _N), law, (top = _exposed(), bottom = _SHUT))
    sides = (top = _exposed(), bottom = _SHUT, left = _SHUT, right = _SHUT)
    column(M) = _gas_solve_deck(box_mesh(collect(0.0:1.0:M), z), law, sides; k = 2)
    ρ = _RING_RADII[2]
    rings = _gas_solve_deck(
        box_mesh(ρ, z; coordinates = Cylindrical()),
        law,
        (top = _exposed(), bottom = _SHUT, right = _SHUT);
        k = 2,
    )
    radial = uniform_mesh(0.01, _N; coordinates = Cylindrical())
    cylinder = _gas_solve_deck(radial, law, (top = _exposed(), bottom = _SHUT))
    r = [x[1] for x in radial.positions]
    p = _rows(_N, 2)
    rows = _gas_solve_deck(
        box_mesh(r, p.x; coordinates = Cylindrical()),
        law,
        (right = _exposed(), bottom = _SHUT, top = _SHUT);
        k = 1,
    )
    return (
        (
            planar,
            [
                ("columns", 2, column(2), :top, (;)),
                ("columns", 4, column(4), :top, (;)),
                ("rings uniform in r", _rings(_N, ρ), rings, :top, (;)),
            ],
        ),
        (cylinder, [("rows uniform along z", p, rows, :right, _AXIS_SERIES)]),
    )
end

# The largest differences of the box from the line over the output times and
# cells: the temperature, and each component's mass over its copy's factor
# relative to the line's largest mass of that component; the exposed face's
# outward mass flux relative to the line's largest; and the largest pore
# pressure at each output time relative to the line's largest.
function _gas_differences(@nospecialize(line), @nospecialize(box), copies, tag)
    p = _copies(copies, _N)
    NC = size(line.m, 1)
    T, mass = 0.0, zeros(NC)
    for k in eachindex(box.t)
        snap = snapshot(box, k)
        for l = 1:_N, c = 1:n_copies(p)
            i = _cell(p, l, c)
            T = max(T, abs(snap.T[i] - line.T[l, k]))
            for j = 1:NC
                mass[j] = max(mass[j], abs(snap.m[j, i] / p.a[c] - line.m[j, l, k]))
            end
        end
    end
    F1, F2 = line.boundary_mass_flux[:top], box.boundary_mass_flux[tag]
    P1, P2 = line.gas.pressure_max, box.gas.pressure_max
    return (;
        T,
        T_scale = maximum(line.T),
        mass = [mass[j] / maximum(abs, view(line.m, j, :, :)) for j = 1:NC],
        outflow = maximum(abs, F2 .- F1) / maximum(abs, F1),
        pressure = maximum(abs, P2 .- P1) / maximum(P1),
    )
end

# The lumped law, with or without Darcy flow: the same steps, the
# temperatures within 1e-8 K, the outflow and the peak pore pressure within
# 1e-8 of their scale.
function _gas_strict(@nospecialize(line), @nospecialize(box), copies, tag)
    @test line.retcode === box.retcode === :Success
    @test snapshot_times(box) == box.t == line.t
    @test _counts(box) == _counts(line)
    d = _gas_differences(line, box, copies, tag)
    @test d.T <= 1e-8
    @test d.outflow <= 1e-8
    @test d.pressure <= 1e-8
    return nothing
end

# The dusty-gas law: its interface solve accepts a guess within 2e-10, so the
# net flux at a nearly uniform face is accurate to some 1e-6 of itself and the
# steps of box and line part. The box is held to the tolerance: the
# temperatures within `reltol` times the line's largest, the outflow and the
# peak pore pressure within ten `reltol`, each component's mass within a
# hundred `reltol` of its scale, the accepted steps within 5 %.
function _gas_tolerance(@nospecialize(line), @nospecialize(box), copies, tag, reltol)
    @test line.retcode === box.retcode === :Success
    @test snapshot_times(box) == box.t == line.t
    accepted = line.statistics.accepted
    @test abs(box.statistics.accepted - accepted) <= 0.05 * accepted
    d = _gas_differences(line, box, copies, tag)
    @test d.T <= reltol * d.T_scale
    @test d.outflow <= 10reltol
    @test d.pressure <= 10reltol
    @test all(<=(100reltol), d.mass)
    return nothing
end

function _gas_after_integration(law, energy)
    reltol = 1e-6
    solved(problem; kwargs...) = solve(
        problem;
        energy_state = energy,
        reltol,
        dt = 0.1,
        saveat = _GAS_TIMES,
        kwargs...,
    )
    for (line, boxes) in _gas_pairs(law)
        l = solved(line)
        for (member, copies, problem, tag, series) in boxes
            box = solved(problem; series...)
            M = n_copies(_copies(copies, _N))
            @testset "$member, M = $M, $law, after integration, $energy form" begin
                if law === :dusty
                    _gas_tolerance(l, box, copies, tag, reltol)
                else
                    _gas_strict(l, box, copies, tag)
                end
            end
        end
    end
end

if !_fast()
    @testset "a box and meridian sections moving gas reproduce the line after integration: $(energy) form" for energy in
                                                                                                               (
        :temperature,
        :enthalpy,
    )
        for law in _GAS_LAWS
            _gas_after_integration(law, energy)
        end
    end
end

# Under the material's frames, after integration: the uniform column of the
# per-axis wood along axis `a` against the box of 2 unit columns under the
# frame laying `a` along them, from the same start, exchanging and sealed as
# the line of the members above, the lumped law with and without Darcy flow,
# held to their strict bounds. Along the first axis the wood is a thousand
# times as permeable across the heated face as along the other two; at a
# relative tolerance of 1e-6 the temperatures of box and line there part by up
# to 5.3e-9 K under Darcy flow, half the bound, so both sides solve that axis
# at 1e-7.
_axis_reltol(a) = a == 1 ? 1e-7 : 1e-6

function _axis_gas_after_integration(law, energy, a)
    reltol = _axis_reltol(a)
    solved(problem) =
        solve(problem; energy_state = energy, reltol, dt = 0.1, saveat = _GAS_TIMES)
    z = [x[1] for x in uniform_mesh(0.01, _N).positions]
    material = _axis_gas_wood(law)
    line = _gas_solve_deck(
        uniform_mesh(0.01, _N; material_axis = a),
        law,
        (top = _exposed(), bottom = _SHUT);
        material,
    )
    sides = (top = _exposed(), bottom = _SHUT, left = _SHUT, right = _SHUT)
    box = _gas_solve_deck(
        box_mesh(collect(0.0:1.0:2), z),
        law,
        sides;
        k = 2,
        material,
        orientation = _lay(a, 2),
    )
    l, b = solved(line), solved(box)
    @testset "columns, axis $a, M = 2, $law, after integration, reltol $reltol, $energy form" begin
        _gas_strict(l, b, 2, :top)
    end
end

if !_fast()
    @testset "a box of columns under the material's frame moving gas reproduces the line along each axis after integration: $(energy) form" for energy in
                                                                                                                                                (
        :temperature,
        :enthalpy,
    )
        for law in (:lumped, :darcy), a = 1:3
            _axis_gas_after_integration(law, energy, a)
        end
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
    top = _top_cell(cp1m)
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
