using Test
using LinearAlgebra
using SparseArrays
using StaticArrays
using OrdinaryDiffEq: DiscreteCallback
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Closures
using Pyrolysis.Closures: held_positions
using Pyrolysis.Kernels: find_kernel, RelativeFluxKernel
using Pyrolysis.Assembly: residual!
using Pyrolysis.Integration: setup, integrate, consistent_state!
using Pyrolysis.ColoredJacobian:
    ColoredJacobianCache,
    dense_jacobian,
    jacobian!,
    jac_prototype,
    jacobian_pattern,
    compare_entries,
    missing_entries
using Pyrolysis.ColoredJacobian:
    _held_unknowns, _tiled_colors, _greedy_colors, _masked_pattern, _pattern_reach

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# A charring solid whose gas does not move, and an inert one.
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
_inert() = Material(
    name = :inert,
    components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
)

_heated() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)

# The solid on `mesh`, heated on the tags `heated` and adiabatic elsewhere, hotter
# along the last axis by 2e4 K/m and along the first by `across` [K/m].
function _problem(
    mesh;
    heated = (:top, :right),
    symmetry = (),
    material = _wood(),
    across = 3e3,
)
    D = length(first(mesh.positions))
    return PyrolysisProblem(
        mesh = mesh,
        material = material,
        bc_set = BoundaryConditionSet(;
            thermal = NamedTuple{heated}(map(_ -> _heated(), heated)),
            symmetry,
        ),
        T_initial = x -> 600.0 + 2e4 * x[D] + across * x[1],
        ξ_initial = material.name === :wood ? [x -> 450.0, x -> 15.0, x -> 0.5] :
                    [x -> 800.0],
        tspan = (0.0, 2.0),
    )
end

const _WIDTH = 0.02
_grid(n, L) = collect(range(0.0, L; length = n + 1))
_box(nx, nz; kw...) = box_mesh(_grid(nx, _WIDTH), _grid(nz, 0.01); kw...)
_sheared() = _box(4, 4; transform = x -> SVector(x[1] + tand(20.0) * x[2], x[2]))
_sector() = sector_mesh(
    range(0.01, 0.02; length = 5),
    range(0.0, π / 3; length = 5);
    pinned = (:inner,),
)
_hexahedra() = box_mesh(_grid(3, 0.015), _grid(3, 0.015), _grid(3, 0.015))

# ============================================================================
# The decks
# ============================================================================

const _WALLS = (:left => 1, :right => 1)

# The moving decks: the mesh's kind and its count of nodes along the first axis, which
# the trial states read; the problem; the closure's keywords; and which coordinates of
# a node that starts at `x` the closure holds, with their count, both by hand from
# where the mesh is pinned (its side at zero along its columns), its walls, the axis
# of a meridian section and its columns: `nothing` where the columns take a direction
# per node, which holds no coordinate by itself.
const _DECKS = (
    # Every node's lateral coordinate, and the heights of the pinned base:
    # (nx + 1)(nz + 1) + (nx + 1).
    (
        name = "a slab of 4 × 4 cells, column closure",
        kind = :quad,
        nodes = 5,
        build = () -> _problem(_box(4, 4)),
        options = (; closure = :column),
        holds = x -> (true, x[2] == 0),
        count = 5 * 5 + 5,
    ),
    # Both coordinates of the pinned base: 2(nx + 1).
    (
        name = "a slab of 4 × 4 cells, potential closure",
        kind = :quad,
        nodes = 5,
        build = () -> _problem(_box(4, 4)),
        options = (; closure = :potential),
        holds = x -> (x[2] == 0, x[2] == 0),
        count = 2 * 5,
    ),
    # (nx + 1)(nz + 1) + (nx + 1).
    (
        name = "a slab of 14 × 9 cells, column closure",
        kind = :quad,
        nodes = 15,
        build = () -> _problem(_box(14, 9)),
        options = (; closure = :column),
        holds = x -> (true, x[2] == 0),
        count = 15 * 10 + 15,
    ),
    # The pinned base, and the lateral coordinate of the nz nodes above it on each of
    # the two walls: 2(nx + 1) + 2nz.
    (
        name = "a slab of 14 × 9 cells between slip walls, potential closure",
        kind = :quad,
        nodes = 15,
        build = () -> _problem(_box(14, 9)),
        options = (; closure = :potential, slip = _WALLS),
        holds = x -> (x[2] == 0 || x[1] == 0 || x[1] == _WIDTH, x[2] == 0),
        count = 2 * 15 + 2 * 9,
    ),
    # Every node's radius, and the heights of the pinned base:
    # (nr + 1)(nz + 1) + (nr + 1).
    (
        name = "a meridian section with axial columns, column closure",
        kind = :meridian,
        nodes = 5,
        build = () -> _problem(_box(4, 4; coordinates = Cylindrical())),
        options = (; closure = :column),
        holds = x -> (true, x[2] == 0),
        count = 5 * 5 + 5,
    ),
    # The pinned base, and the radius of the nz nodes above it on the axis:
    # 2(nr + 1) + nz.
    (
        name = "a meridian section with axial columns, potential closure",
        kind = :meridian,
        nodes = 5,
        build = () -> _problem(_box(4, 4; coordinates = Cylindrical())),
        options = (; closure = :potential),
        holds = x -> (x[2] == 0 || x[1] == 0, x[2] == 0),
        count = 2 * 5 + 4,
    ),
    # Every node's height, and the radius of the axis the columns start from:
    # (nr + 1)(nz + 1) + (nz + 1).
    (
        name = "a meridian section with radial columns, column closure",
        kind = :meridian,
        nodes = 5,
        build = () -> _problem(_box(4, 4; coordinates = Cylindrical(), columns = 1)),
        options = (; closure = :column),
        holds = x -> (x[1] == 0, true),
        count = 5 * 5 + 5,
    ),
    # The radius of the axis alone: nz + 1.
    (
        name = "a meridian section with radial columns, potential closure",
        kind = :meridian,
        nodes = 5,
        build = () -> _problem(_box(4, 4; coordinates = Cylindrical(), columns = 1)),
        options = (; closure = :potential),
        holds = x -> (x[1] == 0, false),
        count = 5,
    ),
    (
        name = "a box sheared by 20°, column closure",
        kind = :quad,
        nodes = 5,
        build = () -> _problem(_sheared()),
        options = (; closure = :column),
        holds = nothing,
        count = 0,
    ),
    (
        name = "a sector between symmetry planes, column closure",
        kind = :quad,
        nodes = 5,
        build = () ->
            _problem(_sector(); heated = (:outer,), symmetry = (:start, :stop)),
        options = (; closure = :column),
        holds = nothing,
        count = 0,
    ),
    # Two lateral coordinates of every node, and the heights of the pinned base:
    # 2(n + 1)³ + (n + 1)².
    (
        name = "a box of 3 × 3 × 3 hexahedra, column closure",
        kind = :hex,
        nodes = 4,
        build = () -> _problem(_hexahedra()),
        options = (; closure = :column),
        holds = x -> (true, true, x[3] == 0),
        count = 2 * 4^3 + 4^2,
    ),
)

# The slab and the meridian sections with axial and with radial columns under the
# column closure, with the deformation gradient's rows.
const _DEFORMING = map((1, 5, 7)) do k
    merge(
        _DECKS[k],
        (;
            name = _DECKS[k].name * ", deformation rows",
            options = (; closure = :column, deformation = true, history = true),
        ),
    )
end

const _ALL_DECKS = (_DECKS..., _DEFORMING...)
const _FORMS = (:temperature, :enthalpy)

# Each deck is set up once per energy form.
const _PREPARED = Dict{Tuple{String,Symbol},Any}()
_prepared(deck, energy) = get!(_PREPARED, (deck.name, energy)) do
    setup(deck.build(); energy_state = energy, use_ale = true, deck.options...)
end

# One flag per unknown of the state: the coordinates `holds` gives by hand, node by
# node, from where the node starts.
function _flags(cp, holds)
    L = cp.def.layout
    flags = falses(state_length(L))
    for (nd, x) in enumerate(cp.problem.mesh.positions), k = 1:dimension(L)
        flags[position_index(L, nd, k)] = holds(x)[k]
    end
    return flags
end

# The colored Jacobian written over a matrix whose stored values are all one.
function _over_ones(cj, u, t)
    J = jac_prototype(cj)
    fill!(nonzeros(J), 1.0)
    return jacobian!(J, cj, u, t)
end

# ============================================================================
# The pattern, the colors and the stored values of a held coordinate
# ============================================================================

function _held_columns(deck)
    cp = _prepared(deck, :temperature)
    def, cj, L = cp.def, cp.jacobian, cp.def.layout
    if deck.holds === nothing
        @test def.closure isa PotentialClosure{<:NodeDirections}
        @test held_positions(def.closure) === nothing
        @test _held_unknowns(def) === nothing
        @test isempty(cj.unseeded)
        return
    end
    held = _flags(cp, deck.holds)
    @test count(held) == deck.count
    D = dimension(L)
    @test held_positions(def.closure) ==
          [held[position_index(L, nd, k)] for nd = 1:n_nodes(L) for k = 1:D]
    @test _held_unknowns(def) == held

    columns = findall(held)
    transposed = permutedims(cj.pattern)
    @test all(j -> rowvals(cj.pattern)[nzrange(cj.pattern, j)] == [j], columns)
    @test all(j -> rowvals(transposed)[nzrange(transposed, j)] == [j], columns)

    @test !any(pass -> any(j -> held[j], pass.columns), cj.passes)
    @test sort(cj.unseeded) == [p for j in columns for p in nzrange(cj.pattern, j)]

    J = _over_ones(cj, cp.u0, 0.5)
    @test all(iszero, nonzeros(J[:, columns]))
    @test all(j -> J[j, j] === 0.0, columns)
end

@testset "a coordinate the closure never moves keeps its diagonal alone, takes no color, and stores zero" begin
    @testset "$(deck.name)" for deck in _ALL_DECKS
        _held_columns(deck)
    end
end

function _nothing_held()
    squeeze = PrescribedCorrection(
        (x, t) -> SVector(-0.2 * x[1] * (1 + sin(3t)), -0.3 * x[2] * cos(2t)),
    )
    line = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 6),
        material = _wood(),
        bc_set = BoundaryConditionSet(thermal = (top = _heated(),)),
        T_initial = z -> 600.0,
        ξ_initial = [z -> 450.0, z -> 15.0, z -> 0.5],
        tspan = (0.0, 1.0),
    )
    for cp in (
        setup(
            _problem(_box(3, 2); material = _inert());
            use_ale = true,
            correction = squeeze,
        ),
        setup(line; use_ale = true),
        setup(_problem(_box(3, 2; fixed = true))),
    )
        @test held_positions(cp.def.closure) === nothing
        @test _held_unknowns(cp.def) === nothing
        @test isempty(cp.jacobian.unseeded)
    end
end

@testset "a prescribed mesh velocity, a moving line and a fixed mesh hold no coordinate" begin
    _nothing_held()
end

# ============================================================================
# The colored Jacobian against dense automatic differentiation
# ============================================================================

# Every cell hot, partly converted and at its own temperature, the multipliers
# consistent with its strain rates.
function _hot_state(cp)
    L, s = cp.def.layout, cp.def.setup
    u = copy(cp.u0)
    for i = 1:n_cells(L)
        m = (300.0, 40.0, 1.0) .* s.reference.volume[i]
        for j in eachindex(m)
            u[mass_index(L, i, j)] = m[j]
        end
        u[energy_index(L, i)] =
            energy_state_value(energy_state(L), s, 850.0 + 20.0 * sin(i), m, i)
    end
    consistent_state!(u, cp.def, cp.ws, 0.5)
    return u
end

# `base` with the nodes of `moves` at the positions given.
function _moved(cp, base, moves)
    L = cp.def.layout
    u = copy(base)
    for (nd, x) in moves, k = 1:dimension(L)
        u[position_index(L, nd, k)] = x[k]
    end
    return u
end

# States a Newton iterate may reach and no solution does, on a lattice of `n` nodes
# along its first axis, the multipliers a smooth nonzero field so that the relative
# fluxes carry something: collapsed faces, flattened, inverted and folded cells, a
# cell without mass and, on a meridian section, a cell's section on the axis and a node
# at a negative radius.
function _trial_states(cp, kind, n)
    L, topo = cp.def.layout, cp.def.setup.topology
    base = copy(cp.u0)
    for i = 1:n_cells(L)
        base[multiplier_index(L, i)] = 1e-7 * sin(1.3i)
    end
    at(nd) = SVector(ntuple(k -> cp.u0[position_index(L, nd, k)], dimension(L)))
    # Cell `n` begins the second row: on a meridian section it lies on the axis.
    emptied = copy(base)
    hollow = kind === :hex ? 14 : n
    for j = 1:n_components(L)
        emptied[mass_index(L, hollow, j)] = -1e-3 * cp.u0[mass_index(L, hollow, j)]
    end
    states = ["a stirred start" => base, "a cell emptied" => emptied]
    add!(name, moves...) = push!(states, name => _moved(cp, base, moves))
    if kind === :hex
        id(a, b, c) = a + (b - 1) * n + (c - 1) * n^2
        face = Set([id(2, 2, 2), id(3, 2, 2), id(2, 3, 2), id(3, 3, 2)])
        q = topo.faces[findfirst(f -> Set(f.nodes) == face, topo.faces)].nodes
        p1, p2, p3 = at(q[1]), at(q[2]), at(q[3])
        raised = p3 + SVector(0.0, 0.0, 0.4norm(p2 - p1))   # out of the face's plane
        # The fourth node makes the face's diagonals parallel.
        add!(
            "a twisted face of zero net area",
            q[3] => raised,
            q[4] => p1 - 0.5 * (raised - p2),
        )
        add!("a collapsed edge", id(2, 2, 2) => at(id(3, 2, 2)))
        add!(
            "a flattened cell",
            (id(a, b, 3) => at(id(a, b, 2)) for a = 2:3 for b = 2:3)...,
        )
        add!(
            "a cell collapsed to a point",
            (id(a, b, c) => at(id(3, 3, 3)) for a = 2:3 for b = 2:3 for c = 2:3)...,
        )
        return states
    end
    node(a, b) = a + (b - 1) * n
    P(a, b) = at(node(a, b))
    add!("a collapsed face", node(3, 3) => P(3, 4))
    add!("a face 1e-13 of its length", node(3, 3) => P(3, 4) - 1e-13 * (P(3, 4) - P(3, 3)))
    add!("a flattened cell", node(3, 4) => P(3, 3), node(4, 4) => P(4, 3))
    add!(
        "an inverted cell",
        node(3, 4) => P(3, 3) - 0.6 * (P(3, 4) - P(3, 3)),
        node(4, 4) => P(4, 3) - 0.6 * (P(4, 4) - P(4, 3)),
    )
    add!(
        "a cell collapsed to a point",
        node(3, 3) => P(4, 4),
        node(4, 3) => P(4, 4),
        node(3, 4) => P(4, 4),
    )
    add!("a bow tie", node(3, 3) => P(4, 3), node(4, 3) => P(3, 3))
    add!("a cell folded onto its neighbour", node(3, 5) => P(3, 3), node(4, 5) => P(4, 3))
    kind === :meridian || return states
    add!(
        "a cell on the axis whose outer edge lies on the axis",
        node(2, 3) => P(1, 3),
        node(2, 4) => P(1, 4),
    )
    add!(
        "a node at a negative radius",
        node(3, 3) => SVector(-0.2 * P(3, 3)[1], P(3, 3)[2]),
    )
    return states
end

function _against_dense(deck, energy; trials)
    cp = _prepared(deck, energy)
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    held = deck.holds === nothing ? nothing : _flags(cp, deck.holds)
    states = ["the start" => copy(cp.u0), "a hot state" => _hot_state(cp)]
    trials && append!(states, _trial_states(cp, deck.kind, deck.nodes))
    difference, dropped = 0.0, 0.0
    for (state, u) in states
        @testset "$state" begin
            Jd = dense_jacobian(def, ws, u, 0.5)
            J = _over_ones(cj, u, 0.5)
            free = without_held_columns(Jd, cp, u, 0.5; J)
            @test isempty(missing_entries(free, cj.pattern))
            compared = compare_entries(Matrix(J), free; rtol = 1e-12)
            @test compared.passed
            difference = max(difference, 1e-12 * compared.worst_ratio)
            if held !== nothing
                # The residual reads the held positions: what is left out is not zero.
                state == "the start" && @test any(!iszero, Jd[:, held])
                dropped = max(dropped, maximum(abs, Jd[:, held]))
            end
        end
    end
    @info "$(deck.name), $energy form: the colored Jacobian against the dense one" states =
        length(states) colors = cj.n_colors difference largest_held_column = dropped
end

# The two energy forms share the mesh's motion and the closure: the fast tier takes
# the trial states in the temperature form alone.
@testset "the colored Jacobian of a moving mesh equals dense automatic differentiation outside the held columns" begin
    @testset "$(deck.name), $energy form" for deck in _ALL_DECKS, energy in _FORMS
        _against_dense(deck, energy; trials = !_fast() || energy === :temperature)
    end
end

function _tiled_deck(energy)
    cp = _prepared(_DECKS[3], energy)
    def, cj = cp.def, cp.jacobian
    tiled = _tiled_colors(
        cj.pattern,
        def.layout,
        def.setup.topology,
        _pattern_reach(def),
        _held_unknowns(def),
    )
    @test tiled !== nothing
    # 13 colors of cells times 4 unknowns a cell, and 24 of nodes for their heights.
    @test cj.n_colors == 13 * 4 + 24
end

@testset "the slab of 14 × 9 cells under the column closure takes the tiling's colors" begin
    @testset "$energy form" for energy in _FORMS
        _tiled_deck(energy)
    end
end

# ============================================================================
# A held coordinate through a solve
# ============================================================================

# The solve of `deck` over (0, 2) s with what its accepted steps show of the held
# coordinates: whether those held by hand and those the closure names keep their
# start in every bit, how far the others move, and the last state and step.
function _observed_solve(build, options, holds, energy)
    cp = setup(build(); energy_state = energy, use_ale = true, options...)
    L = cp.def.layout
    held = _flags(cp, holds)
    by_hand = findall(held)
    named = held_positions(cp.def.closure)
    D = dimension(L)
    by_closure =
        [position_index(L, nd, k) for nd = 1:n_nodes(L) for k = 1:D if named[D*(nd-1)+k]]
    free(k) = [j for j in (position_index(L, nd, k) for nd = 1:n_nodes(L)) if !held[j]]
    keeps(u, set) = all(j -> u[j] === cp.u0[j], set)
    displacement(u, set) = maximum(j -> abs(u[j] - cp.u0[j]), set; init = 0.0)
    steps, hand_kept, closure_kept = Ref(0), Ref(true), Ref(true)
    moved, across = Ref(0.0), Ref(0.0)
    u_end, h_end = copy(cp.u0), Ref(0.0)
    lateral, all_free = free(1), reduce(vcat, (free(k) for k = 1:D))
    observer = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> begin
            u = integrator.u
            steps[] += 1
            hand_kept[] &= keeps(u, by_hand)
            closure_kept[] &= keeps(u, by_closure)
            moved[] = max(moved[], displacement(u, all_free))
            across[] = max(across[], displacement(u, lateral))
            copyto!(u_end, u)
            h_end[] = integrator.t - integrator.tprev
        end;
        save_positions = (false, false),
    )
    sol = integrate(cp; callback = observer)
    return (;
        cp,
        held,
        retcode = sol.retcode,
        t = sol.t[end],
        steps = steps[],
        accepted = sol.statistics.accepted,
        hand_kept = hand_kept[],
        closure_kept = closure_kept[],
        moved = moved[],
        across = across[],
        u = u_end,
        h = h_end[],
    )
end

# The slab of 20 × 10 cells under the column closure, heated on top, solved once per
# energy form: every node keeps to its column, so its lateral coordinate is held.
const _COLUMN_SOLVES = Dict{Symbol,Any}()
_column_solve(energy) = get!(_COLUMN_SOLVES, energy) do
    _observed_solve(
        () -> _problem(_box(20, 10); heated = (:top,), across = 0.0),
        (; closure = :column),
        x -> (true, x[2] == 0),
        energy,
    )
end

function _kept_in_columns(energy)
    r = _column_solve(energy)
    # (nx + 1)(nz + 1) + (nx + 1).
    @test count(r.held) == 21 * 11 + 21
    @test r.retcode === :Success
    @test r.steps == r.accepted
    @test r.hand_kept
    @test r.closure_kept
    @test r.moved > 0
    @info "the slab of 20 × 10 cells under the column closure, $energy form" r.steps r.moved
end

# A slab with one wall and one free side: its nodes move across the columns, but for
# those of the wall and the pinned base.
function _kept_beside_a_free_side(energy)
    r = _observed_solve(
        () -> _problem(_box(4, 8); heated = (:top,), across = 0.0),
        (; closure = :potential, slip = (:left => 1,)),
        x -> (x[1] == 0 || x[2] == 0, x[2] == 0),
        energy,
    )
    # 2(nx + 1) + nz.
    @test count(r.held) == 2 * 5 + 8
    @test r.retcode === :Success
    @test r.steps == r.accepted
    @test r.hand_kept
    @test r.closure_kept
    @test r.moved > 0
    @test r.across > 1e-6 * _WIDTH
    @info "the slab of 4 × 8 cells with a free side, $energy form" r.steps r.moved r.across
end

const _SOLVE_FORMS = _fast() ? (:temperature,) : _FORMS

@testset "a held coordinate keeps its start through a moving solve: the column closure" begin
    @testset "$energy form" for energy in _SOLVE_FORMS
        _kept_in_columns(energy)
    end
end

@testset "a held coordinate keeps its start through a moving solve: a free side" begin
    @testset "$energy form" for energy in _SOLVE_FORMS
        _kept_beside_a_free_side(energy)
    end
end

# ============================================================================
# A step's increment
# ============================================================================

# The diagonal coefficient of Rodas5P.
const _STAGE_γ = 0.21193756319429014

# The Jacobian on the pattern that keeps the held columns whole, every column seeded.
function _whole_jacobian(cp, u, t)
    def = cp.def
    whole = _masked_pattern(
        jacobian_pattern(
            def.layout,
            def.setup.topology;
            closure = def.closure,
            reach = _pattern_reach(def),
            reconstruction = find_kernel(RelativeFluxKernel, def.kernels) !== nothing,
        ),
        def.setup.mask,
        def.layout,
    )
    colors, K = _greedy_colors(whole)
    @test all(>(0), colors)
    cj = ColoredJacobianCache(def, cp.ws, whole, whole, colors, K)
    return jacobian!(jac_prototype(cj), cj, u, t)
end

function _increments()
    r = _column_solve(:temperature)
    cp, u, t, held = r.cp, r.u, r.t, r.held
    M = spdiagm(Float64.(is_differential(cp.def.layout)))
    J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, t)
    J_whole = _whole_jacobian(cp, u, t)
    # The two differ in what they hold of the held columns.
    @test nnz(J[:, held]) == count(held)
    @test any(!iszero, J_whole[:, held])
    b = zeros(length(u))
    residual!(b, u, cp.def, t, cp.ws)
    increment(J) = lu(M / (_STAGE_γ * r.h) - J) \ b
    x, x_whole = increment(J), increment(J_whole)
    @test all(iszero, x[held])
    @test all(iszero, x_whole[held])
    ratio = maximum(abs.(x .- x_whole) ./ (cp.abstol .+ cp.reltol .* abs.(u)))
    @info "two increments of one step, with and without the held columns" r.h ratio largest =
        maximum(abs.(x) ./ (cp.abstol .+ cp.reltol .* abs.(u)))
    @test ratio <= 1e-8
end

@testset "a step's increment does not read the held columns" begin
    _increments()
end
