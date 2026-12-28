using Test
using Random
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes:
    corner_jacobians, invalid_corner, cell_valid, cell_extents, cell_corners
using Pyrolysis.States
using Pyrolysis.Integration:
    setup, integrate, consistent_state!, inadmissible, DomainCheck, constraint_residual
using Pyrolysis.Integration: evaluate!

# The unit square with its fourth corner at (a, a): corner Jacobians 1, a, a,
# 2a − 1 and area a, so for 1/4 < a < 1/2 the cell has a positive area and is
# folded at its fourth corner.
_kite(a) = (SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 1.0), SVector(a, a))

# The unit cube with its last corner at (a, a, a): corner Jacobians 1 at the
# corners next to the origin, a at the three next to the moved one, and
# 3a − 2 at the moved one.
_cube(a) = ntuple(
    c ->
        c == 8 ? SVector(a, a, a) :
        SVector{3,Float64}(ntuple(k -> (c - 1) >> (k - 1) & 1, 3)),
    8,
)

@testset "corner Jacobians against hand values" begin
    for a in (0.8, 0.6, 0.45, 0.3, 0.2)
        J = corner_jacobians(_kite(a))
        @test collect(J) ≈ [1.0, a, a, 2a - 1] rtol = 1e-14
        @test cell_volume_quadrature(_kite(a)) ≈ a rtol = 1e-14
        @test invalid_corner(_kite(a)) == (a > 0.5 ? 0 : 4)
        @test cell_valid(_kite(a)) == (a > 0.5)
    end
    for a in (1.0, 0.8, 0.6, 0.5)
        J = corner_jacobians(_cube(a))
        @test collect(J) ≈ [1.0, 1.0, 1.0, a, 1.0, a, a, 3a - 2] rtol = 1e-14
        @test invalid_corner(_cube(a)) == (a > 2 / 3 ? 0 : 8)
    end
    # A turned rectangle: every corner its area.
    θ = 0.3
    R = @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)]
    p = map(
        q -> R * q,
        (SVector(0.0, 0.0), SVector(2.0, 0.0), SVector(0.0, 0.5), SVector(2.0, 0.5)),
    )
    @test all(J -> J ≈ 1.0, corner_jacobians(p))
end

@testset "a line's validity is its node order" begin
    rng = Xoshiro(20261209)
    pairs = Tuple{Float64,Float64}[]
    for _ = 1:2500
        x = 10 * randn(rng)
        push!(pairs, (x, x + abs(randn(rng))))       # ordered
        push!(pairs, (x, x - abs(randn(rng))))       # crossed
        push!(pairs, (x, x))                         # equal
        push!(pairs, (x, rand(rng, Bool) ? nextfloat(x) : prevfloat(x)))
    end
    push!(pairs, (0.0, floatmin(Float64) / 4), (floatmin(Float64) / 4, 0.0), (-0.0, 0.0))
    @test length(pairs) > 10_000
    for (x0, x1) in pairs
        p = (SVector(x0), SVector(x1))
        @test corner_jacobians(p) === (x1 - x0, x1 - x0)
        @test cell_valid(p) == !(x1 <= x0)
    end
end

@testset "cell_mesh refuses a folded cell" begin
    positions = collect(_kite(0.4))
    @test_throws "cell 1 is not valid" cell_mesh(
        positions,
        [(1, 2, 3, 4)];
        tag = (i, k, s) -> :side,
    )
    @test_throws "corner node 4" cell_mesh(
        positions,
        [(1, 2, 3, 4)];
        tag = (i, k, s) -> :side,
    )
    @test cell_mesh(collect(_kite(0.6)), [(1, 2, 3, 4)]; tag = (i, k, s) -> :side) isa
          Mesh{2}
    cube = collect(_cube(0.6))
    @test_throws "corner node 8" cell_mesh(cube, [Tuple(1:8)]; tag = (i, k, s) -> :side)
end

# A char-forming solid whose gas does not move, and an inert one.
function _wood()
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 0.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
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
    components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2),),
)

# A 2 cm × 1 cm slab of `nx` columns over rows 1, 2, 3 and 4 mm tall,
# distorted inside a fixed outline, heated on top.
_bend(x) = SVector(
    x[1] + 0.001sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0002sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)
function _slab(material; nx = 4, transform = _bend, T0 = 700.0)
    wood = material.name === :wood
    return PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 0.02; length = nx + 1),
            [0.0, 0.001, 0.003, 0.006, 0.01];
            transform,
        ),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),),
        ),
        T_initial = x -> T0 - 1e4 * x[2],
        ξ_initial = wood ? [x -> 450.0, x -> 15.0, x -> 0.5] : [x -> 800.0],
        tspan = (0.0, 1.0),
    )
end

# The scaled constraint residual of the domain test at `u`.
function _scaled(check, u; t = 0.5)
    evaluate!(check, u, t)
    return constraint_residual(check, check.ws.derived, check.ws.contributions, t)
end

_swirl(x, t) = 2e-4 * SVector(-(x[2] - 0.005), x[1] - 0.01) * cos(t)

@testset "the constraint residual by closure: $(energy) form" for energy in
                                                                  (:temperature, :enthalpy)
    @testset "the potential closure between slip walls" begin
        cp = setup(
            _slab(_wood());
            energy_state = energy,
            use_ale = true,
            closure = :potential,
            slip = (:left => 1, :right => 1),
        )
        L = cp.def.layout
        g = cp.ws.derived.geometry
        # Unequal node weights and distorted cells.
        W = [
            sum(
                g.cell_node_volume[a, i] for i = 1:n_cells(L), a = 1:4 if
                cp.def.setup.topology.cells[i].nodes[a] == nd
            ) for nd = 1:n_nodes(L)
        ]
        @test maximum(W) / minimum(W) > 4
        check = DomainCheck(cp)
        u = copy(cp.u0)
        @test _scaled(check, u) <= 1
        # A reacting state, made consistent.
        for i = 1:n_cells(L)
            u[energy_index(L, i)] *= 1.05 + 0.02 * sin(i)
        end
        consistent_state!(u, cp.def, cp.ws, 0.5)
        @test _scaled(check, u) <= 1
        for i in (1, 6, n_cells(L))
            v = copy(u)
            row = multiplier_index(L, i)
            v[row] += 100 * cp.abstol[row]
            @test _scaled(check, v) > 1
        end
        # The domain test rejects the proposal with a wrong multiplier row once
        # the integrator's error test accepts it, and leaves it to that test
        # otherwise.
        v = copy(u)
        v[multiplier_index(L, 6)] += 100 * cp.abstol[multiplier_index(L, 6)]
        @test check(u, nothing, 0.5) == false
        @test check(v, nothing, 0.5) == true
        check.error_test[] = Pyrolysis.Integration._ErrorTestWrapper(() -> false)
        @test check(v, nothing, 0.5) == false
    end
    @testset "a prescribed mesh velocity" begin
        cp = setup(
            _slab(_inert());
            energy_state = energy,
            use_ale = true,
            correction = PrescribedCorrection(_swirl),
        )
        L = cp.def.layout
        check = DomainCheck(cp)
        u = copy(cp.u0)
        consistent_state!(u, cp.def, cp.ws, 0.5)
        @test _scaled(check, u) <= 1
        for (nd, k) in ((1, 1), (7, 2), (n_nodes(L), 1))
            v = copy(u)
            row = velocity_index(L, nd, k)
            v[row] += 100 * cp.abstol[row]
            @test _scaled(check, v) > 1
        end
    end
    @testset "the column closure of a single column" begin
        cp = setup(
            _slab(_wood(); nx = 1, transform = identity);
            energy_state = energy,
            use_ale = true,
            closure = :column,
        )
        L = cp.def.layout
        check = DomainCheck(cp)
        u = copy(cp.u0)
        for i = 1:n_cells(L)
            u[energy_index(L, i)] *= 1.05 + 0.02 * sin(i)
        end
        consistent_state!(u, cp.def, cp.ws, 0.5)
        @test _scaled(check, u) <= 1
        for i = 1:n_cells(L)
            v = copy(u)
            row = multiplier_index(L, i)
            v[row] += 100 * cp.abstol[row]
            @test _scaled(check, v) > 1
        end
    end
end

@testset "the domain monitor names a folded cell on a mesh of two dimensions" begin
    # A 2 × 2 box whose centre node, moved toward the far corner, crosses the
    # diagonal of the upper right cell between its neighbours.
    problem = PyrolysisProblem(
        mesh = box_mesh([0.0, 0.5, 1.0], [0.0, 0.5, 1.0]),
        material = _inert(),
        bc_set = BoundaryConditionSet(thermal = (top = AdiabaticBC(),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    centre(x, t) = 16x[1] * (1 - x[1]) * x[2] * (1 - x[2]) * SVector(1.0, 1.0)
    cp = setup(problem; use_ale = true, correction = PrescribedCorrection(centre))
    L = cp.def.layout
    check = DomainCheck(cp)
    u = copy(cp.u0)
    for k = 1:2
        u[position_index(L, 5, k)] = 0.8
    end
    @test inadmissible(u, L, cp.def.setup, cp.abstol)
    @test check(u, nothing, 0.1) == true
    @test check.monitor.outcome === :invalid_cell
    @test occursin("cell 4 is not valid", check.monitor.message)
    @test occursin("corner node 5", check.monitor.message)
    # A passing proposal clears it.
    @test check(copy(cp.u0), nothing, 0.1) == false
    @test check.monitor.outcome === :none
    # Integrated, the solve ends before the fold, with that outcome.
    sol = @test_logs (:warn, r"cell 4 is about to fold") match_mode = :any solve(
        problem;
        use_ale = true,
        correction = PrescribedCorrection(centre),
    )
    @test sol.retcode === :Terminated
    @test sol.outcome === :invalid_cell
    @test sol.t[end] < 1.0
    @test isempty(sol.z) && isempty(sol.correction_velocity)
end

@testset "a line's crossed nodes set no outcome" begin
    line = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 4),
        material = _inert(),
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
        ),
        T_initial = z -> 500.0,
        ξ_initial = [z -> 800.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(line; use_ale = true)
    L = cp.def.layout
    check = DomainCheck(cp)
    u = copy(cp.u0)
    u[position_index(L, 3)] = u[position_index(L, 4)] + 1e-4
    @test inadmissible(u, L, cp.def.setup, cp.abstol)
    @test check(u, nothing, 0.1) == true
    @test check.monitor.outcome === :none
    @test check.monitor.message == ""
end

# An inert solid at 500 K, insulated, on `mesh`, over 1 s.
_insulated(mesh) = PyrolysisProblem(
    mesh = mesh,
    material = _inert(),
    bc_set = BoundaryConditionSet(thermal = (top = AdiabaticBC(),)),
    T_initial = x -> 500.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 1.0),
)

# The nodes, cells and boundary tags of the slab of 2 columns over rows 1, 2, 3
# and 4 mm tall, each node moved by `move`, with the keyword `columns` of
# `cell_mesh`.
function _slab_cells(; move = identity, kw...)
    box = _slab(_inert(); nx = 2, transform = identity).mesh
    (; faces, cells) = box.topology
    return cell_mesh(
        move.(box.positions),
        [cell.nodes for cell in cells];
        tag = (i, k, s) -> faces[cells[i].faces[2k-1+s]].tag,
        pinned = (:bottom,),
        kw...,
    )
end

# The rate at which the meshes below are compressed [1/s]: a length L falls as
# L exp(−α t) and reaches half its own at ln 2/α.
const _SQUEEZE = 2.0

# The compression of `mesh` at the velocity `w`, solved until its thickness stop,
# whose warning matches `named`.
function _thickness_stop(mesh, w, min_thickness, named)
    sol = @test_logs (:warn, named) match_mode = :any solve(
        _insulated(mesh);
        use_ale = true,
        correction = PrescribedCorrection(w),
        min_thickness,
    )
    @test sol.retcode === :Terminated
    @test sol.outcome === :min_thickness
    @test sol.t[end] ≈ log(2) / _SQUEEZE rtol = 1e-4
    return sol
end

@testset "the thickness stop on a mesh with columns reads its shortest line of nodes" begin
    # The columns are 10 mm tall and their rows 1, 2, 3 and 4 mm: every cell is
    # thinner than the lengths the stops are set at. Nodes 1 to 3 are the
    # bottom's and 13 to 15 the top's.
    squeeze(x, t) = SVector(0.0, -_SQUEEZE * x[2])
    box = _slab(_inert(); nx = 2, transform = identity).mesh
    @testset "every column compressed alike" begin
        _thickness_stop(
            box,
            squeeze,
            5e-3,
            r"the line of nodes from node [123] \(:bottom\) to node 1[345] \(:top\) is .* m long, at min_thickness = 0\.005 m",
        )
    end
    @testset "columns compressed in proportion to their distance from the left side" begin
        # The rate is α at the right side, whose line is the shortest.
        _thickness_stop(
            box,
            (x, t) -> SVector(0.0, -_SQUEEZE * x[2] * x[1] / 0.02),
            5e-3,
            r"the line of nodes from node 3 \(:bottom\) to node 15 \(:top\) is .* m long, at min_thickness = 0\.005 m",
        )
    end
    @testset "a column at min_thickness at the start is refused, one just above it stops at once" begin
        cp = setup(
            _insulated(box);
            use_ale = true,
            correction = PrescribedCorrection(squeeze),
        )
        @test_throws r"the line of nodes from node [123] \(:bottom\) to node 1[345] \(:top\) is 0\.01 m long at the start, not more than min_thickness = 0\.01 m$" integrate(
            cp;
            min_thickness = 0.01,
        )
        just = @test_logs (:warn, r"m long") match_mode = :any integrate(
            cp;
            min_thickness = prevfloat(0.01),
        )
        @test just.outcome === :min_thickness
        @test just.t[end] < 1e-6
    end
    @testset "the shortest of columns of unequal length" begin
        # The top falls across the width: the columns are 10, 9 and 8 mm tall.
        mesh = _slab_cells(; move = x -> SVector(x[1], x[2] * (1 - 10x[1])), columns = 2)
        @test [mesh.positions[n][2] for n = 13:15] ≈ [0.01, 0.009, 0.008] rtol = 1e-14
        cp = setup(
            _insulated(mesh);
            use_ale = true,
            correction = PrescribedCorrection(squeeze),
        )
        @test_throws "the line of nodes from node 3 (:bottom) to node 15 (:top) is 0.008 m long at the start, not more than min_thickness = 0.0085 m" integrate(
            cp;
            min_thickness = 8.5e-3,
        )
    end
    @testset "radial columns of a meridian section" begin
        # Three rings 2, 3 and 5 mm thick from the axis, two rows tall; nodes
        # 1, 5 and 9 lie on the axis and 4, 8 and 12 on the right side.
        section = box_mesh(
            [0.0, 0.002, 0.005, 0.01],
            [0.0, 0.005, 0.01];
            coordinates = Cylindrical(),
            columns = 1,
        )
        _thickness_stop(
            section,
            (x, t) -> SVector(-_SQUEEZE * x[1], 0.0),
            5e-3,
            r"the line of nodes from node [159] \(:axis\) to node (4|8|12) \(:right\) is .* m long, at min_thickness = 0\.005 m",
        )
    end
end

@testset "the thickness stop on a mesh without columns reads its thinnest live cell" begin
    # The mesh declares no columns, so it has no line of nodes to measure, and
    # the thickness read is a cell's: the bottom row's, 1 mm tall, reaches half
    # its own at ln 2/α.
    squeeze(x, t) = SVector(0.0, -_SQUEEZE * x[2])
    mesh = _slab_cells()
    @test mesh.topology.columns === nothing
    _thickness_stop(mesh, squeeze, 0.5e-3, r"cell [12] is .* m across")
    # A cell at min_thickness at the start is refused; one just above it starts
    # and stops at once.
    x = reduce(vcat, mesh.positions)
    e = minimum(
        minimum(cell_extents(cell_corners(x, mesh.topology, i))) for
        i = 1:n_cells(mesh.topology)
    )
    @test e ≈ 1e-3 rtol = 1e-12
    cp = setup(_insulated(mesh); use_ale = true, correction = PrescribedCorrection(squeeze))
    @test_throws "not more than min_thickness" integrate(cp; min_thickness = e)
    just = @test_logs (:warn, r"m across") match_mode = :any integrate(
        cp;
        min_thickness = prevfloat(e),
    )
    @test just.outcome === :min_thickness
    @test just.t[end] < 1e-6
end

@testset "a second-order reaction between slip walls and in a column, integrated" begin
    # Against the line of the same column: the mesh moves with the solid in
    # both, the box by its closure.
    material = Material(
        name = :wood,
        components = _wood().components,
        reactions = (
            Reaction(
                :pyrolysis,
                1 => (2, 3);
                A = 1e10,
                E = 1.5e5,
                h = -3e5,
                yields = (0.25, 0.75),
                n = 2.0,
            ),
        ),
    )
    top =
        RadiativeFluxBC(5e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)
    Ξ = (z -> 450.0, z -> 15.0, z -> 0.5)
    line = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 20),
        material = material,
        bc_set = BoundaryConditionSet(thermal = (top = top, bottom = AdiabaticBC())),
        T_initial = z -> 300.0,
        ξ_initial = collect(Ξ),
        tspan = (0.0, 60.0),
    )
    box(M) = PyrolysisProblem(
        mesh = box_mesh(
            collect(range(0.0, M; length = M + 1)),
            collect(range(0.0, 0.01; length = 21)),
        ),
        material = material,
        bc_set = BoundaryConditionSet(thermal = (top = top,)),
        T_initial = x -> 300.0,
        ξ_initial = [x -> f(x[2]) for f in Ξ],
        tspan = (0.0, 60.0),
    )
    saveat = collect(0.0:10.0:60.0)
    s1 = solve(line; use_ale = true, saveat, dt = 0.1)
    @test s1.retcode === :Success
    for (M, kw) in (
        (1, (; closure = :potential, slip = (:left => 1, :right => 1))),
        (2, (; closure = :potential, slip = (:left => 1, :right => 1))),
        (1, (; closure = :column)),
    )
        s2 = solve(box(M); use_ale = true, saveat, dt = 0.1, kw...)
        @test s2.retcode === :Success
        @test s2.t == s1.t
        @test snapshot_times(s2) == s1.t
        @test s2.statistics.largest_constraint_residual <= 1
        dT = maximum(
            abs(snapshot(s2, k).T[c+(l-1)*M] - s1.T[l, k]) for
            l = 1:20, c = 1:M, k in eachindex(s1.t)
        )
        @info "second order, moving, M = $M, $(keys(kw)): max |ΔT| = $dT K"
        @test dT <= 1e-4
    end
end

# ============================================================================
# Trial states with collapsed faces and cells
# ============================================================================

using LinearAlgebra: dot, norm
using Pyrolysis.Assembly: residual!
using Pyrolysis.Closures
using Pyrolysis.ColoredJacobian:
    dense_jacobian, jacobian!, jac_prototype, compare_entries, missing_entries

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))

const _XS = collect(range(0.0, 0.02; length = 5))
const _ZS = collect(range(0.0, 0.01; length = 5))
const _X3 = collect(range(0.0, 0.015; length = 4))

_heated() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)

# The problem of the trial states on `mesh`: heated on the tag `heated`, `sides`
# on the right, adiabatic elsewhere; the axis of a meridian section and the
# planes `symmetry` take no condition.
function _trial_problem(mesh, material; sides = AdiabaticBC(), heated = :top, symmetry = ())
    D = length(first(mesh.positions))
    topo = mesh.topology
    axis = isempty(axis_faces(topo)) ? () : (:axis,)
    thermal = (;
        (
            t => (t === heated ? _heated() : t === :right ? sides : AdiabaticBC()) for
            t in boundary_tags(topo) if !(t in axis || t in symmetry)
        )...
    )
    return PyrolysisProblem(
        mesh = mesh,
        material = material,
        bc_set = BoundaryConditionSet(; thermal, symmetry),
        T_initial = x -> 600.0 + 2e4 * x[D] + 3e3 * x[1],
        ξ_initial = material.name === :wood ? [x -> 450.0, x -> 15.0, x -> 0.5] :
                    [x -> 800.0],
        tspan = (0.0, 2.0),
    )
end
_squeeze(x, t) = SVector(-0.2 * x[1] * (1 + sin(3t)), -0.3 * x[2] * cos(2t))
_squeeze3(x, t) =
    SVector(-0.2 * x[1] * (1 + sin(3t)), 0.1 * x[2] * x[1] / 0.015, -0.3 * x[3] * cos(2t))

# A meridian section from the axis under the column closure, its columns along the
# coordinate axis `columns`.
_column_section(energy; columns, deformation = false) = setup(
    _trial_problem(box_mesh(_XS, _ZS; coordinates = Cylindrical(), columns), _wood());
    energy_state = energy,
    use_ale = true,
    closure = :column,
    deformation,
)

# On a meridian section the box's first side is the axis, where the radial
# part of `_squeeze` vanishes.
const _TRIAL_DECKS = (
    (
        "2D, fixed",
        :quad,
        e -> setup(
            _trial_problem(box_mesh(_XS, _ZS; fixed = true), _wood());
            energy_state = e,
        ),
    ),
    (
        "2D, potential closure between slip walls",
        :quad,
        e -> setup(
            _trial_problem(box_mesh(_XS, _ZS), _wood());
            energy_state = e,
            use_ale = true,
            closure = :potential,
            slip = (:left => 1, :right => 1),
        ),
    ),
    (
        "2D, prescribed velocity",
        :quad,
        e -> setup(
            _trial_problem(
                box_mesh(_XS, _ZS),
                _inert();
                sides = ConvectiveBC(h = 20.0, T_inf = 300.0),
            );
            energy_state = e,
            use_ale = true,
            correction = PrescribedCorrection(_squeeze),
        ),
    ),
    (
        "meridian section, fixed",
        :meridian,
        e -> setup(
            _trial_problem(
                box_mesh(_XS, _ZS; coordinates = Cylindrical(), fixed = true),
                _wood(),
            );
            energy_state = e,
        ),
    ),
    (
        "meridian section, potential closure with a slip side",
        :meridian,
        e -> setup(
            _trial_problem(box_mesh(_XS, _ZS; coordinates = Cylindrical()), _wood());
            energy_state = e,
            use_ale = true,
            closure = :potential,
            slip = (:right => 1,),
        ),
    ),
    (
        "meridian section, prescribed velocity",
        :meridian,
        e -> setup(
            _trial_problem(
                box_mesh(_XS, _ZS; coordinates = Cylindrical()),
                _inert();
                sides = ConvectiveBC(h = 20.0, T_inf = 300.0),
            );
            energy_state = e,
            use_ale = true,
            correction = PrescribedCorrection(_squeeze),
        ),
    ),
    (
        "2D, column closure, deformation rows",
        :quad,
        e -> setup(
            _trial_problem(box_mesh(_XS, _ZS), _wood());
            energy_state = e,
            use_ale = true,
            closure = :column,
            deformation = true,
        ),
    ),
    (
        "meridian section, column closure with axial columns",
        :meridian,
        e -> _column_section(e; columns = 2),
    ),
    (
        "meridian section, column closure with axial columns, deformation rows",
        :meridian,
        e -> _column_section(e; columns = 2, deformation = true),
    ),
    (
        "meridian section, column closure with radial columns",
        :meridian,
        e -> _column_section(e; columns = 1),
    ),
    (
        "meridian section, column closure with radial columns, deformation rows",
        :meridian,
        e -> _column_section(e; columns = 1, deformation = true),
    ),
    (
        "meridian section, potential closure with a slip side, deformation rows",
        :meridian,
        e -> setup(
            _trial_problem(box_mesh(_XS, _ZS; coordinates = Cylindrical()), _wood());
            energy_state = e,
            use_ale = true,
            closure = :potential,
            slip = (:right => 1,),
            deformation = true,
        ),
    ),
    (
        "3D, potential closure between slip walls",
        :hex,
        e -> setup(
            _trial_problem(box_mesh(_X3, _X3, _X3), _wood());
            energy_state = e,
            use_ale = true,
            closure = :potential,
            slip = (:left => 1, :right => 1),
        ),
    ),
    (
        "3D, prescribed velocity",
        :hex,
        e -> setup(
            _trial_problem(
                box_mesh(_X3, _X3, _X3),
                _inert();
                sides = ConvectiveBC(h = 20.0, T_inf = 300.0),
            );
            energy_state = e,
            use_ale = true,
            correction = PrescribedCorrection(_squeeze3),
        ),
    ),
)

# Node (a, b) of the 5 × 5 lattice and (a, b, c) of the 4 × 4 × 4 one, the
# first axis fastest.
_node(a, b) = a + (b - 1) * 5
_node3(a, b, c) = a + (b - 1) * 4 + (c - 1) * 16
_at(cp, nd) =
    (L = cp.def.layout; SVector(ntuple(k -> cp.u0[position_index(L, nd, k)], dimension(L))))
function _moved(cp, base, moves)
    L = cp.def.layout
    u = copy(base)
    for (nd, x) in moves, k = 1:dimension(L)
        u[position_index(L, nd, k)] = x[k]
    end
    return u
end
# Under the potential closure the multipliers set the node velocities: a
# smooth nonzero field of them makes the relative fluxes carry something.
function _stirred(cp)
    L = cp.def.layout
    u = copy(cp.u0)
    if is_moving(L) && closure_unknowns(L) === :multipliers
        for i = 1:n_cells(L)
            u[multiplier_index(L, i)] = 1e-7 * sin(1.3i)
        end
    end
    return u
end
function _emptied(cp, base, i)
    L = cp.def.layout
    u = copy(base)
    for j = 1:n_components(L)
        u[mass_index(L, i, j)] = -1e-3 * cp.u0[mass_index(L, i, j)]
    end
    return u
end

# States of the cells and the nodes on the axis of a meridian section: the axis nodes
# below zero by less than their radial tolerances, which the domain test admits; the
# column of cells on the axis folded onto it, thinned to 1e-13 of its width and turned
# past it; a cell on the axis whose section has no height, and one whose section is a
# point of the axis; and the whole section without a width, and at one point.
function _axis_states(cp, base)
    L = cp.def.layout
    P = (a, b) -> _at(cp, _node(a, b))
    tol(b) = cp.abstol[position_index(L, _node(1, b), 1)]
    column(scale) = [_node(2, b) => SVector(scale * P(2, b)[1], P(2, b)[2]) for b = 1:5]
    return [
        "an axis node below zero by half its tolerance" =>
            _moved(cp, base, [_node(1, 3) => SVector(-0.5tol(3), P(1, 3)[2])]),
        "every axis node below zero by 0.99 of its tolerance" =>
            _moved(cp, base, [_node(1, b) => SVector(-0.99tol(b), P(1, b)[2]) for b = 1:5]),
        "the column of cells on the axis collapsed onto it" =>
            _moved(cp, base, [_node(2, b) => P(1, b) for b = 1:5]),
        "the column of cells on the axis at 1e-13 of its width" =>
            _moved(cp, base, column(1e-13)),
        "the column of cells on the axis turned past it" => _moved(cp, base, column(-0.3)),
        "a cell on the axis of zero height" =>
            _moved(cp, base, [_node(1, 3) => P(1, 2), _node(2, 3) => P(2, 2)]),
        "a cell on the axis collapsed to a point of it" => _moved(
            cp,
            base,
            [_node(1, 3) => P(1, 2), _node(2, 3) => P(1, 2), _node(2, 2) => P(1, 2)],
        ),
        "the outer side of the section on the axis" =>
            _moved(cp, base, [_node(5, b) => P(1, b) for b = 1:5]),
        "every node at one point of the axis" =>
            _moved(cp, base, [_node(a, b) => P(1, 1) for a = 1:5 for b = 1:5]),
    ]
end

function _trial_states(cp, kind)
    base = _stirred(cp)
    s = ["start" => base]
    if kind === :hex
        P = nd -> _at(cp, nd)
        want = Set([_node3(2, 2, 2), _node3(3, 2, 2), _node3(2, 3, 2), _node3(3, 3, 2)])
        q = cp.def.setup.topology.faces[findfirst(
            fc -> Set(fc.nodes) == want,
            cp.def.setup.topology.faces,
        )].nodes
        p1, p2, p3 = P(q[1]), P(q[2]), P(q[3])
        p3t = p3 + SVector(0.0, 0.0, 0.4norm(p2 - p1))   # out of the face's plane
        p4t = p1 - 0.5 * (p3t - p2)                      # the diagonals parallel
        append!(
            s,
            [
                "a twisted face of zero net area" =>
                    _moved(cp, base, [q[3] => p3t, q[4] => p4t]),
                "a collapsed edge" =>
                    _moved(cp, base, [_node3(2, 2, 2) => P(_node3(3, 2, 2))]),
                "a flattened cell" => _moved(
                    cp,
                    base,
                    [_node3(a, b, 3) => P(_node3(a, b, 2)) for a = 2:3 for b = 2:3],
                ),
                "a cell collapsed to a point" => _moved(
                    cp,
                    base,
                    [
                        _node3(a, b, c) => P(_node3(3, 3, 3)) for a = 2:3 for b = 2:3
                        for c = 2:3
                    ],
                ),
                "a cell emptied" => _emptied(cp, base, 14),
            ],
        )
        return s
    end
    if is_moving(cp.def.layout)
        P = (a, b) -> _at(cp, _node(a, b))
        append!(
            s,
            [
                "a collapsed face" => _moved(cp, base, [_node(3, 3) => P(3, 4)]),
                "a face 1e-13 of its length" => _moved(
                    cp,
                    base,
                    [_node(3, 3) => P(3, 4) - 1e-13 * (P(3, 4) - P(3, 3))],
                ),
                "a flattened cell" =>
                    _moved(cp, base, [_node(3, 4) => P(3, 3), _node(4, 4) => P(4, 3)]),
                "an inverted cell" => _moved(
                    cp,
                    base,
                    [
                        _node(3, 4) => P(3, 3) - 0.6 * (P(3, 4) - P(3, 3)),
                        _node(4, 4) => P(4, 3) - 0.6 * (P(4, 4) - P(4, 3)),
                    ],
                ),
                "a cell collapsed to a point" => _moved(
                    cp,
                    base,
                    [
                        _node(3, 3) => P(4, 4),
                        _node(4, 3) => P(4, 4),
                        _node(3, 4) => P(4, 4),
                    ],
                ),
                "a bow tie" =>
                    _moved(cp, base, [_node(3, 3) => P(4, 3), _node(4, 3) => P(3, 3)]),
                "a cell folded onto its neighbour" =>
                    _moved(cp, base, [_node(3, 5) => P(3, 3), _node(4, 5) => P(4, 3)]),
            ],
        )
        # On a meridian section: the outer edge of the cell on the axis in the
        # third row moved onto the axis, so that the cell's section is a
        # segment of the axis, its outer face of zero area and its top and
        # bottom faces of zero length; and an interior node moved past the
        # axis to a negative radius.
        kind === :meridian && append!(
            s,
            [
                "a cell on the axis whose outer edge lies on the axis" =>
                    _moved(cp, base, [_node(2, 3) => P(1, 3), _node(2, 4) => P(1, 4)]),
                "a node at a negative radius" => _moved(
                    cp,
                    base,
                    [_node(3, 3) => SVector(-0.2 * P(3, 3)[1], P(3, 3)[2])],
                ),
                _axis_states(cp, base)...,
            ],
        )
    end
    # Cell 5 begins the second row: on a meridian section it lies on the axis.
    push!(
        s,
        (kind === :meridian ? "a cell on the axis emptied" : "a cell emptied") =>
            _emptied(cp, base, 5),
    )
    return s
end

@testset "finite residual and Jacobian at collapsed faces and cells: $name, $(energy) form" for (
        name,
        kind,
        build,
    ) in _TRIAL_DECKS,
    energy in (:temperature, :enthalpy)

    cp = build(energy)
    def, ws = cp.def, cp.ws
    for (state, u) in _trial_states(cp, kind)
        @testset "$state" begin
            du = zeros(length(u))
            residual!(du, u, def, 0.5, ws)
            @test all(isfinite, du)
            Jd = dense_jacobian(def, ws, u, 0.5)
            J = Matrix(jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, 0.5))
            @test all(isfinite, Jd)
            @test all(isfinite, J)
            Jd_free = without_held_columns(Jd, cp, u, 0.5; J)
            @test compare_entries(J, Jd_free; rtol = 1e-12).passed
        end
    end
end

# On dyadic coordinates the cell A = (2, 2) of a 3 × 3 box spans [−a, a]²;
# its upper neighbour B is folded onto it (B's top nodes on A's bottom nodes)
# and given A's unknowns, so B is A mirrored across their face. On a meridian
# section the box is shifted by 3a in r, its first side on the axis, and the
# two centroids are equal in every bit: the image of B in A's fit lies on A's
# centre, its weight `1/dot(d′, d′)` is infinite and the normal matrices of
# both cells are not finite, which the fit's branch on a determinant that is
# not positive turns into the zero gradient. On the planar box they differ in
# a last bit and the weight is finite.
function _folded_pair(coordinates, kw, energy; columns = nothing, base = cp -> copy(cp.u0))
    rz = coordinates isa Cylindrical
    a = 2.0^-7
    xs = [-3a, -a, a, 3a]
    nd(i, j) = i + (j - 1) * 4
    problem = PyrolysisProblem(
        mesh = box_mesh(rz ? xs .+ 3a : xs, xs; coordinates, columns),
        material = _inert(),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
        T_initial = x -> 600.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(problem; energy_state = energy, use_ale = true, kw...)
    def, ws = cp.def, cp.ws
    L = def.layout
    topo = def.setup.topology
    cell(ns) = findfirst(c -> Set(c.nodes) == Set(ns), topo.cells)
    cA = cell([nd(2, 2), nd(3, 2), nd(2, 3), nd(3, 3)])
    cB = cell([nd(2, 3), nd(3, 3), nd(2, 4), nd(3, 4)])
    f = findfirst(fc -> Set(fc.nodes) == Set([nd(2, 3), nd(3, 3)]), topo.faces)
    u = _moved(cp, base(cp), [nd(2, 4) => _at(cp, nd(2, 2)), nd(3, 4) => _at(cp, nd(3, 2))])
    for j = 1:n_components(L)
        u[mass_index(L, cB, j)] = u[mass_index(L, cA, j)]
    end
    u[energy_index(L, cB)] = u[energy_index(L, cA)]
    du = zeros(length(u))
    residual!(du, u, def, 0.5, ws)
    # The image of B in A's gradient fit across their face, as the fit forms it
    # from the geometry of this evaluation, and the two cells' gradients.
    K = Pyrolysis.Kernels
    kernel = K.find_kernel(K.ConductionKernel, def.kernels)
    g, ds = ws.derived.geometry, ws.derived
    n = g.face_normal[f]
    Kn_A, Kn_B = K._flux_direction(kernel.frames, ds, cA, n),
    K._flux_direction(kernel.frames, ds, cB, n)
    s = dot(n, g.cell_center[cB] - g.face_center[f])
    d = g.cell_center[cB] - g.cell_center[cA] + s * (Kn_A - Kn_B) / dot(n, Kn_B)
    ∇A, ∇B = (K.cell_gradient(ws.contributions, Val(2), i) for i in (cA, cB))
    @info "the folded pair's image on $(rz ? "a meridian section" : "a planar box"): " *
          "dot(d′, d′) = $(dot(d, d))"
    if rz
        @test dot(d, d) == 0.0
    else
        @test 0 < dot(d, d) < 1e-30
    end
    @test all(isfinite, du)
    Jd = dense_jacobian(def, ws, u, 0.5)
    J = Matrix(jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, 0.5))
    @test all(isfinite, Jd)
    @test all(isfinite, J)
    Jd_free = without_held_columns(Jd, cp, u, 0.5; J)
    @test isempty(missing_entries(Jd_free, cp.jacobian.pattern))
    @test compare_entries(J, Jd_free; rtol = 1e-12).passed
    if rz
        @test iszero(J - Jd_free)
        @test iszero(∇A)
        @test iszero(∇B)
    end
end

@testset "a cell folded onto its neighbour, their centres a rounding apart: $name, $(energy) form" for (
        name,
        kw,
    ) in (
        (
            "potential closure between slip walls",
            (; closure = :potential, slip = (:left => 1, :right => 1)),
        ),
        ("prescribed velocity", (; correction = PrescribedCorrection(_squeeze))),
    ),
    energy in (:temperature, :enthalpy)

    _folded_pair(Planar(), kw, energy)
end

@testset "a cell folded onto its neighbour on a meridian section, their centres equal: $name, $(energy) form" for (
        name,
        kw,
    ) in (
        (
            "potential closure with a slip side",
            (; closure = :potential, slip = (:right => 1,)),
        ),
        ("prescribed velocity", (; correction = PrescribedCorrection(_squeeze))),
    ),
    energy in (:temperature, :enthalpy)

    _folded_pair(Cylindrical(), kw, energy)
end

@testset "a cell folded onto its neighbour under the column closure: $name, $(energy) form" for (
        name,
        coordinates,
        columns,
    ) in (
        ("planar", Planar(), 2),
        ("a meridian section, axial columns", Cylindrical(), 2),
        ("a meridian section, radial columns", Cylindrical(), 1),
    ),
    energy in (:temperature, :enthalpy)

    _folded_pair(coordinates, (; closure = :column), energy; columns, base = _stirred)
end

# Meshes that move by the column closure, heated on the free end of their
# columns and, on a box, on the side beside it, each with the form the closure
# holds its free subspaces and its cells' weights in: a flag per component
# where the columns run along an axis, a projector per node where they do not,
# a weight per cell on a meridian section whose columns run along its axis.
const _COLUMN_DECKS = (
    (
        "a slab",
        :quad,
        PotentialClosure{BitVector,Nothing},
        () -> _trial_problem(box_mesh(_XS, _ZS), _wood(); sides = _heated()),
    ),
    (
        "a meridian section, axial columns",
        :meridian,
        PotentialClosure{BitVector,Vector{Float64}},
        () -> _trial_problem(
            box_mesh(_XS, _ZS; coordinates = Cylindrical()),
            _wood();
            sides = _heated(),
        ),
    ),
    (
        "a meridian section, radial columns",
        :meridian,
        PotentialClosure{BitVector,Nothing},
        () -> _trial_problem(
            box_mesh(_XS, _ZS; coordinates = Cylindrical(), columns = 1),
            _wood();
            sides = _heated(),
        ),
    ),
    (
        "a sector between symmetry planes",
        :quad,
        PotentialClosure{<:NodeDirections,Nothing},
        () -> _trial_problem(
            sector_mesh(
                range(0.01, 0.02; length = 5),
                range(0.0, π / 3; length = 5);
                pinned = (:inner,),
            ),
            _wood();
            heated = :outer,
            symmetry = (:start, :stop),
        ),
    ),
    (
        "a box sheared by 20°",
        :quad,
        PotentialClosure{<:NodeDirections,Nothing},
        () -> _trial_problem(
            box_mesh(_XS, _ZS; transform = x -> SVector(x[1] + tand(20.0) * x[2], x[2])),
            _wood();
            sides = _heated(),
        ),
    ),
    (
        "a box of hexahedra",
        :hex,
        PotentialClosure{BitVector,Nothing},
        () -> _trial_problem(box_mesh(_X3, _X3, _X3), _wood(); sides = _heated()),
    ),
)

# Every cell hot, partly converted and at its own temperature, the multipliers
# consistent with its strain rates.
function _hot_state(cp)
    L = cp.def.layout
    s = cp.def.setup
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

function _column_containment(kind, form, build, energy)
    cp = setup(build(); energy_state = energy, use_ale = true, closure = :column)
    @test cp.def.closure isa form
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    states = [
        "the initial state" => copy(cp.u0),
        "a hot state" => _hot_state(cp),
        _trial_states(cp, kind)...,
    ]
    worst = 0.0
    for (state, u) in states
        @testset "$state" begin
            du = zeros(length(u))
            residual!(du, u, def, 0.5, ws)
            @test all(isfinite, du)
            Jd = dense_jacobian(def, ws, u, 0.5)
            J = Matrix(jacobian!(jac_prototype(cj), cj, u, 0.5))
            @test all(isfinite, Jd)
            @test all(isfinite, J)
            Jd_free = without_held_columns(Jd, cp, u, 0.5; J)
            @test isempty(missing_entries(Jd_free, cj.pattern))
            compared = compare_entries(J, Jd_free; rtol = 1e-12)
            @test compared.passed
            worst = max(worst, 1e-12 * compared.worst_ratio)
        end
    end
    return length(states), worst
end

@testset "the column closure's colored Jacobian equals the dense one at physical and trial states: $name, $(energy) form" for (
        name,
        kind,
        form,
        build,
    ) in _COLUMN_DECKS,
    energy in (:temperature, :enthalpy)

    states, worst = _column_containment(kind, form, build, energy)
    @info "column closure, $name, $(energy) form: largest difference of the colored " *
          "Jacobian from the dense one over its row's largest entry" states worst
end

# At a reacting state whose multipliers are consistent: the slope the constraint
# test scales each multiplier row by is the row's diagonal entry of the
# Jacobian, and the test tells a multiplier 100 of its tolerances off.
function _constraint_slope(name, form, build, energy)
    cp = setup(build(); energy_state = energy, use_ale = true, closure = :column)
    cl, L, topo = cp.def.closure, cp.def.layout, cp.def.setup.topology
    @test cl isa form
    check = DomainCheck(cp)
    u = _hot_state(cp)
    @test _scaled(check, u) <= 1
    @test all(check.ws.derived.active)
    ds = check.ws.derived
    slopes = [
        Closures._multiplier_slope(cl, topo, ds.geometry, ds.active, i) for i = 1:n_cells(L)
    ]
    @test all(>(0), slopes)
    J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, 0.5)
    diagonal = [J[multiplier_index(L, i), multiplier_index(L, i)] for i = 1:n_cells(L)]
    @test all(abs.(slopes .- diagonal) .<= 1e-12 .* abs.(diagonal))
    scaled = map(1:n_cells(L)) do i
        v = copy(u)
        row = multiplier_index(L, i)
        v[row] += 100 * cp.abstol[row]
        _scaled(check, v)
    end
    @test all(>(1), scaled)
    @info "constraint test under the column closure, $name, $(energy) form" largest_slope_error =
        maximum(abs.(slopes ./ diagonal .- 1)) consistent = _scaled(check, u) perturbed =
        extrema(scaled)
end

@testset "the constraint test's slope is the balance row's derivative in its own multiplier: $name, $(energy) form" for (
        name,
        _,
        form,
        build,
    ) in _COLUMN_DECKS[[
        1,
        2,
        4,
    ]],
    energy in (:temperature, :enthalpy)

    _constraint_slope(name, form, build, energy)
end

@testset "the metric of a collapsed face and cell" begin
    M = Pyrolysis.Meshes
    function metric(mesh, moves)
        topo = mesh.topology
        D = length(first(mesh.positions))
        p = copy(mesh.positions)
        for (nd, to) in moves
            p[nd] = mesh.positions[to]
        end
        g = MeshGeometry{Float64}(topo)
        geometry!(g, reduce(vcat, p), topo.cross_section, topo)
        return g, p
    end
    face(topo, ns) = findfirst(fc -> Set(fc.nodes) == Set(ns), topo.faces)
    cell(topo, ns) = findfirst(c -> Set(c.nodes) == Set(ns), topo.cells)
    # 3 × 3 nodes, 0.01 apart; node 5 is the centre.
    mesh = box_mesh([0.0, 0.01, 0.02], [0.0, 0.01, 0.02])
    topo = mesh.topology
    ℓ = M.LENGTH_FLOOR_FRACTION * topo.reference_length
    # A face collapsed (node 5 on node 6): the floor's area, no normal, its
    # nodes' position for a centre.
    g, p = metric(mesh, [5 => 6])
    f = face(topo, [5, 6])
    @test g.face_area[f] ≈ ℓ rtol = 1e-15
    @test all(iszero, g.face_normal[f])
    @test g.face_center[f] == p[6]
    @test all(v -> all(isfinite, v), g.cell_center)
    # A cell flattened (its top nodes 4, 5 on its bottom nodes 1, 2): its
    # corners' mean.
    g, p = metric(mesh, [4 => 1, 5 => 2])
    i = cell(topo, [1, 2, 4, 5])
    @test g.cell_volume[i] == 0
    @test g.cell_center[i] ≈ (p[1] + p[2] + p[4] + p[5]) / 4 rtol = 1e-15
    # A cell collapsed to a point (nodes 2, 4, 5 on node 1): that point.
    g, p = metric(mesh, [2 => 1, 4 => 1, 5 => 1])
    @test g.cell_center[cell(topo, [1, 2, 4, 5])] == p[1]
    # A bow tie (nodes 1 and 2 swapped): zero volume, a nonzero moment, the
    # corners' mean.
    g, p = metric(mesh, [1 => 2, 2 => 1])
    i = cell(topo, [1, 2, 4, 5])
    @test abs(g.cell_volume[i]) <= 1e-20
    @test g.cell_center[i] ≈ (p[1] + p[2] + p[4] + p[5]) / 4 rtol = 1e-15
    # Hexahedra: a cell collapsed to a point.
    hex = box_mesh([0.0, 0.01, 0.02], [0.0, 0.01, 0.02], [0.0, 0.01, 0.02])
    i = 1
    corners = hex.topology.cells[i].nodes
    g, p = metric(hex, [c => corners[1] for c in corners[2:end]])
    @test g.cell_center[i] == p[corners[1]]
    @test all(isfinite, g.face_area)
    @test all(n -> all(isfinite, n), g.face_normal)
    @test all(c -> all(isfinite, c), g.face_center)
end

# ============================================================================
# The radius of a meridian section
# ============================================================================

using Pyrolysis.Kernels: find_kernel, ConductionKernel, RelativeFluxKernel, TwoPoint

# The nodes of the axis faces of `topo`, sorted.
_axis_nodes(topo) = sort(unique(nd for f in axis_faces(topo) for nd in topo.faces[f].nodes))

# A solid cylinder 1 cm in radius and 1 cm tall, the meridian section of 3 × 3
# cells, heated on top; rows of four nodes, the first of each on the axis.
_rz_cylinder(material) = PyrolysisProblem(
    mesh = box_mesh(
        [0.0, 0.003, 0.007, 0.01],
        [0.0, 0.002, 0.005, 0.01];
        coordinates = Cylindrical(),
    ),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),),
    ),
    T_initial = x -> 700.0 - 1e4 * x[2],
    ξ_initial = material.name === :wood ? [x -> 450.0, x -> 15.0, x -> 0.5] : [x -> 800.0],
    tspan = (0.0, 1.0),
)

# The node positions of the state `u` of a moving mesh, flat.
_positions(u, L) =
    [u[position_index(L, nd, k)] for k = 1:dimension(L), nd = 1:n_nodes(L)][:]

@testset "a meridian section refuses a node at a negative radius by name" begin
    z = [0.0, 0.004, 0.01]
    caught = @test_throws ArgumentError box_mesh(
        [-1e-12, 0.004, 0.01],
        z;
        coordinates = Cylindrical(),
    )
    @test occursin(
        "node 1 lies at the negative radius -1.0e-12",
        sprint(showerror, caught.value),
    )
    @test box_mesh([0.0, 0.004, 0.01], z; coordinates = Cylindrical()) isa Mesh{2}
end

# An axis node's radius is held at zero by its row, and a factorisation can
# leave it a rounding below: the domain test admits a radius below zero by
# less than the node's radial position tolerance, and rejects one beyond it,
# naming that node. A test of `r < 0` would end a solve on the rounding.
function _radius_in_the_check(energy)
    cp = setup(
        _rz_cylinder(_wood());
        energy_state = energy,
        use_ale = true,
        closure = :potential,
        slip = (:right => 1,),
    )
    L = cp.def.layout
    topo = cp.def.setup.topology
    axis = _axis_nodes(topo)
    @test axis == [1, 5, 9, 13]
    # Two axis nodes above the pinned bottom.
    a, b = axis[2], axis[3]
    ka, kb = position_index(L, a, 1), position_index(L, b, 1)
    @test cp.u0[ka] === 0.0
    @test cp.u0[kb] === 0.0
    @test 1e-20 < cp.abstol[ka]
    # A rounding below zero: admitted, and the domain test accepts the state.
    u = copy(cp.u0)
    u[ka] = -1e-20
    @test !inadmissible(u, L, cp.def.setup, cp.abstol)
    @test DomainCheck(cp)(u, nothing, 0.0) == false
    # Twice the tolerance below zero: every cell stays valid, the state does not.
    v = copy(cp.u0)
    v[kb] = -2 * cp.abstol[kb]
    x = _positions(v, L)
    @test all(i -> cell_valid(cell_corners(x, topo, i)), 1:n_cells(L))
    @test inadmissible(v, L, cp.def.setup, cp.abstol)
    # Both: the domain test rejects the state and names the node beyond its
    # tolerance and its radius, not the node within it.
    v[ka] = -1e-20
    check = DomainCheck(cp)
    @test check(v, nothing, 0.0) == true
    @test check.monitor.outcome === :invalid_cell
    message = check.monitor.message
    @test occursin("node $b lies at the negative radius $(v[kb])", message)
    @test !occursin("node $a ", message)
end

@testset "the radius in the domain test: $(energy) form" for energy in
                                                             (:temperature, :enthalpy)
    _radius_in_the_check(energy)
end

# A prescribed motion that keeps the outline of the cylinder of `_rz_cylinder`.
_rz_stir(x, t) = 2e-2 * SVector(x[1] * (0.01 - x[1]), x[2] * (0.01 - x[2])) * cos(t)

# The relative fluxes of a meridian section floor each face's area at 1e-8 of
# its area at the reference metric; an axis face, of no area, carries nothing.
function _area_floors()
    planar = setup(
        _slab(_inert(); nx = 2, transform = identity);
        use_ale = true,
        correction = PrescribedCorrection(_swirl),
    )
    @test find_kernel(RelativeFluxKernel, planar.def.kernels).area_floor === nothing
    problem = _rz_cylinder(_inert())
    cp = setup(problem; use_ale = true, correction = PrescribedCorrection(_rz_stir))
    floors = find_kernel(RelativeFluxKernel, cp.def.kernels).area_floor
    @test floors isa Vector{Float64}
    topo = cp.def.setup.topology
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, problem.mesh.positions), topo.cross_section, topo)
    @test floors == 1e-8 .* abs.(g.face_area)
    @test length(axis_faces(topo)) == 3
    @test findall(iszero, floors) == sort(axis_faces(topo))
end

@testset "the relative fluxes floor the face areas of a meridian section only" begin
    _area_floors()
end

# Off a meridian section `:axis` names a side like any other tag: it takes a
# condition, its faces no mirror datum, and its nodes move freely. The box is
# K-orthogonal, so its conduction is two-point and holds no mirror table
# whatever the tags; the box with its rows sheared by 0.5° fits gradients,
# and its conduction holds no mirror table either.
function _axis_as_a_tag()
    line = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 4; coordinates = Cylindrical(), bottom = :axis),
        material = _inert(),
        bc_set = BoundaryConditionSet(
            thermal = (axis = HeatFluxBC(1e4), top = ConvectiveBC(h = 10.0, T_inf = 300.0)),
        ),
        T_initial = r -> 500.0,
        ξ_initial = [r -> 800.0],
        tspan = (0.0, 1.0),
    )
    sides = ((:axis, :right), (:bottom, :top))
    function tagged_box(shear)
        b = box_mesh(
            [0.0, 0.01, 0.02],
            [0.0, 0.005, 0.01];
            transform = p -> SVector(p[1], p[2] + tand(shear) * p[1]),
        )
        return PyrolysisProblem(
            mesh = cell_mesh(
                b.positions,
                [c.nodes for c in b.topology.cells];
                tag = (i, k, s) -> sides[k][s+1],
            ),
            material = _inert(),
            bc_set = BoundaryConditionSet(
                thermal = (
                    axis = HeatFluxBC(1e4),
                    top = ConvectiveBC(h = 10.0, T_inf = 300.0),
                ),
            ),
            T_initial = x -> 500.0,
            ξ_initial = [x -> 800.0],
            tspan = (0.0, 1.0),
        )
    end
    box = tagged_box(0.0)
    for (problem, two_point) in ((line, false), (box, true), (tagged_box(0.5), false))
        topo = problem.mesh.topology
        @test :axis in boundary_tags(topo)
        @test isempty(axis_faces(topo))
        cp = setup(problem)
        conduction = find_kernel(ConductionKernel, cp.def.kernels)
        @test (conduction isa ConductionKernel{<:TwoPoint}) == two_point
        @test conduction.mirror === nothing
        @test isempty(axis_faces(cp.def.setup.topology))
    end
    # Under the potential closure the side's nodes keep both components free.
    cp = setup(box; use_ale = true, closure = :potential)
    topo = cp.def.setup.topology
    side =
        sort(unique(nd for f in boundary_faces(topo, :axis) for nd in topo.faces[f].nodes))
    free = cp.def.closure.free
    @test all(nd -> nd in topo.pinned || (free[2*nd-1] && free[2*nd]), side)
    @test any(nd -> !(nd in topo.pinned), side)
end

@testset "off a meridian section :axis is an ordinary tag" begin
    _axis_as_a_tag()
end

# ============================================================================
# Solves driven out of the domain on a meridian section
# ============================================================================

# A prescribed velocity: a uniform part and a bump on the section
# [2, 12] mm × [0, 10] mm, zero on its outline and one at its centre.
struct _Drive
    uniform::SVector{2,Float64}
    bump::SVector{2,Float64}
end
function (w::_Drive)(x, t)
    s, z = (x[1] - 0.002) / 0.01, x[2] / 0.01
    return w.uniform + 16 * s * (1 - s) * z * (1 - z) * w.bump
end

# An inert hollow body of revolution, its section that of `_Drive`'s bump in
# 2 × 2 cells, heated on top, under the prescribed velocity `w`.
_driven(w, energy) = setup(
    PyrolysisProblem(
        mesh = box_mesh(
            [0.002, 0.007, 0.012],
            [0.0, 0.005, 0.01];
            coordinates = Cylindrical(),
        ),
        material = _inert(),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
        T_initial = x -> 600.0 + 1e4 * x[2],
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    );
    energy_state = energy,
    use_ale = true,
    correction = PrescribedCorrection(w),
)

const _POLICIES = (("Rodas5P", rodas5p_policy()), ("KenCarp4", kencarp4_policy()))

# The body carried toward the axis at 4 mm/s: its cells keep their shapes,
# and its inner side reaches r = 0 at 0.5 s. The domain test admits a radius
# below zero within the nodes' radial tolerance and rejects every proposal
# beyond it, naming the node and its radius; the steps fall below `dtmin` and
# the solve ends with :invalid_cell at the tolerance. Under KenCarp4 the
# Newton iterations of a step that crosses it run through iterates past it.
function _through_the_axis(energy, policy)
    speed = 0.004
    cp = _driven(_Drive(SVector(-speed, 0.0), zero(SVector{2,Float64})), energy)
    L = cp.def.layout
    inner =
        [k for k in (position_index(L, nd, 1) for nd = 1:n_nodes(L)) if cp.u0[k] == 0.002]
    @test length(inner) == 3
    sol = @test_logs (
        :warn,
        r"invalid_cell: node [147] lies at the negative radius -[0-9.e-]+, beyond its position tolerance",
    ) match_mode = :any integrate(cp; integrator_policy = policy)
    @test sol.retcode !== :Success
    @test sol.outcome === :invalid_cell
    # The last accepted state: the inner side below the axis, within its
    # tolerance, at the time it crosses.
    u = sol.raw_solution.u[end]
    @test all(k -> -cp.abstol[k] <= u[k] < 0, inner)
    @test sol.t[end] ≈ 0.002 / speed rtol = 1e-6
end

@testset "a hollow body carried through the axis ends with :invalid_cell under $name: $(energy) form" for (
        name,
        policy,
    ) in _POLICIES,
    energy in (:temperature, :enthalpy)

    _through_the_axis(energy, policy)
end

using Pyrolysis.Integration: least_corner_fraction
using OrdinaryDiffEq: DiscreteCallback

# The body's centre node carried by the bump along the diagonal of the
# section toward the diagonal of its outer upper cell, where that cell folds, at
# (9.5, 7.5) mm: the planar fold above, on a meridian section. With the node a
# part δ of the cell's side along both axes from where it starts, the cell's
# corner Jacobians are as 1 − 2δ, 1 − δ, 1 − δ and 1, the smallest
# (1 − 2δ)/(1 − δ) of their mean. The solve ends where that is 0.05, at
# δ = 0.95/1.95, short of the fold, naming the cell, with :invalid_cell; every
# accepted state before is above the limit.
function _folded_in_a_solve(energy, policy)
    cp = _driven(_Drive(zero(SVector{2,Float64}), SVector(0.01, 0.01)), energy)
    L, topo = cp.def.layout, cp.def.setup.topology
    # The smallest corner fraction and its cell, over every cell's corners.
    function smallest(u)
        x = [u[position_index(L, nd, k)] for nd = 1:n_nodes(topo) for k = 1:2]
        return findmin(i -> corner_fraction(cell_corners(x, topo, i)), 1:n_cells(topo))
    end
    steps =
        @NamedTuple{t::Float64, smallest::Tuple{Float64,Int}, named::Tuple{Float64,Int}}[]
    recorder = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> begin
            u = integrator.u
            named = least_corner_fraction(u, L, topo)
            push!(steps, (; integrator.t, smallest = smallest(u), named))
        end;
        save_positions = (false, false),
    )
    sol = @test_logs (
        :warn,
        r"solve\(\): the solve ends at t = .*, where cell 4 is about to fold: the Jacobian of its map at a corner is 0\.0[45].* of its mean over the corners \(:invalid_cell\)",
    ) match_mode = :any integrate(cp; integrator_policy = policy, callback = recorder)
    @test sol.retcode === :Terminated
    @test sol.outcome === :invalid_cell
    @test sol.t[end] < 1.0
    u = sol.raw_solution.u[end]
    q, cell = least_corner_fraction(u, L, topo)
    @test cell == 4
    @test abs(q - 0.05) <= 1e-10
    @test (q, cell) == smallest(u)
    node = SVector(u[position_index(L, 5, 1)], u[position_index(L, 5, 2)])
    @test node ≈ SVector(0.007, 0.005) .+ 0.005 * 0.95 / 1.95 rtol = 1e-9
    @test length(steps) == sol.statistics.accepted
    @test steps[end].t == sol.t[end]
    @test count(step -> !(step.smallest[1] > 0.05), steps[1:(end-1)]) == 0
    @test count(step -> step.named != step.smallest, steps) == 0
    @info "a hollow body about to fold, $energy form" t = sol.t[end] q - 0.05 cell Tuple(
        node,
    ) sol.statistics.accepted sol.statistics.rejected
end

@testset "a hollow body about to fold on its meridian section ends with :invalid_cell under $name: $(energy) form" for (
        name,
        policy,
    ) in _POLICIES,
    energy in (:temperature, :enthalpy)

    _folded_in_a_solve(energy, policy)
end

# ============================================================================
# The axis radius through a moving solve
# ============================================================================

using SparseArrays: nzrange, nonzeros, rowvals

# The Newton matrix the integrator factored last, in its own linear cache or
# its nonlinear solver's.
function _newton_matrix(cache)
    hasproperty(cache, :nlsolver) && (cache = cache.nlsolver.cache)
    return cache.linsolve.A
end

# The largest ratio, over the columns `rows` of the Newton matrix `W`, of a
# column's largest entry off the diagonal to its diagonal.
function _pivot_ratio(W, rows)
    ratio = 0.0
    for j in rows
        off = 0.0
        for p in nzrange(W, j)
            rowvals(W)[p] == j || (off = max(off, abs(nonzeros(W)[p])))
        end
        ratio = max(ratio, off / abs(W[j, j]))
    end
    return ratio
end

# A reacting body of revolution 1 cm in radius and height, its section of
# 8 × 4 cells from the axis between slip walls at its ends, heated on its
# side: under the potential closure it shrinks radially, the radial component
# of its axis nodes held. An axis node's radial row of the Newton matrix is
# its diagonal alone, the mass matrix's 1 over γh, with a zero right-hand
# side; its column holds the entries of the rows of the cells around the
# node. A factorisation that pivots on that diagonal returns an increment of
# exactly zero, so the radius stays +0.0 in every bit. The default linear
# solver of this mesh, UMFPACK behind the union filter, does so whatever the
# column holds: the row, its diagonal alone in the union, is a singleton, which
# UMFPACK eliminates on that diagonal before it factors the rest; pivoting by a
# threshold alone keeps the diagonal while the column's largest entry is below
# the threshold's inverse times it (1e3 for UMFPACK's symmetric strategy). That
# ratio, read at every accepted step in the matrix factored last, is printed;
# the radius is asserted +0.0 at every accepted step, at every saved time and
# in the final state, under the default linear solver.
function _axis_bits(energy, name, policy)
    problem = PyrolysisProblem(
        mesh = box_mesh(
            first.(stretched_mesh(0.01, 8, 1.1).positions),
            collect(range(0.0, 0.01; length = 5));
            coordinates = Cylindrical(),
            pinned = (),
        ),
        material = _wood(),
        bc_set = BoundaryConditionSet(thermal = (right = _heated(),)),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 60.0),
        output_times = collect(0.0:10.0:60.0),
    )
    cp = setup(
        problem;
        energy_state = energy,
        use_ale = true,
        closure = :potential,
        slip = (:bottom => 2, :top => 2),
    )
    L = cp.def.layout
    axis = _axis_nodes(cp.def.setup.topology)
    rows = [position_index(L, nd, 1) for nd in axis]
    @test length(axis) == 5
    @test all(j -> cp.u0[j] === 0.0, rows)
    ratio = Ref(0.0)
    held = Ref(true)
    observer = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> begin
            held[] &= all(j -> integrator.u[j] === 0.0, rows)
            ratio[] =
                max(ratio[], _pivot_ratio(_newton_matrix(integrator.cache), rows))
        end;
        save_positions = (false, false),
    )
    sol = integrate(cp; integrator_policy = policy, callback = observer)
    @test sol.retcode === :Success
    @info "the axis radius under $name, $energy form: the largest ratio of an axis " *
          "column's largest entry to its diagonal in the Newton matrix, $(ratio[])"
    @test held[]
    saved = [snapshot(sol, k).x[nd][1] for nd in axis, k in eachindex(sol.t)]
    @test all(r -> r === 0.0, saved)
    u = sol.raw_solution.u[end]
    @test all(j -> u[j] === 0.0, rows)
    # The body shrinks radially.
    outer = position_index(L, n_nodes(L), 1)
    @test u[outer] < cp.u0[outer] - 1e-4
end

@testset "the axis radius stays +0.0 through a moving solve under $name: $(energy) form" for (
        name,
        policy,
    ) in _POLICIES,
    energy in (:temperature, :enthalpy)

    _axis_bits(energy, name, policy)
end

# ============================================================================
# The K-orthogonality of the gas transport and what `setup` refuses of gas on
# a mesh of more than one dimension
# ============================================================================

using Logging
using LinearAlgebra: norm
using Pyrolysis.Kernels:
    find_kernel,
    FaceFrames,
    ConvectedFrames,
    GasTransportKernel,
    ThermalBoundaryKernel,
    axis_coefficients,
    dropped_conductance,
    gas_orthogonality,
    exchanging_faces,
    face_peclet,
    steady_direction

const _GAS_MODELS = (:lumped, :darcy, :dusty)

# A wood that chars and makes a pyrolysis gas, air in its pores, under the
# lumped law with its transfer coefficient alone, the lumped law with Darcy
# flow, or the dusty-gas law. `k_axes` gives each solid a conductivity per
# material axis; `closed` closes the pore channel (no transfer coefficient, no
# permeability).
function _gas_wood(model; k_axes = false, closed = false)
    λ, κ, transport =
        model === :lumped ? (1e-5, 0.0, LumpedTransfer()) :
        model === :darcy ? (1e-6, 1e-11, LumpedTransfer()) :
        (
            0.0,
            1e-13,
            DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0),
        )
    closed && ((λ, κ) = (0.0, 0.0))
    kw = k_axes ? PerAxis(3.5, 0.15, 0.012) : 0.15
    kc = k_axes ? PerAxis(1.2, 0.08, 0.007) : 0.08
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = kw,
        ε = 0.9,
        λ = λ,
        κ = κ,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = kc,
        ε = 0.95,
        λ = 3λ,
        κ = 10κ,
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
        components = (wood, char, gas, air),
        reactions = (rxn,),
        gas_transport = transport,
    )
end

_gas_heated() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)
_gas_side() = ConvectiveBC(h = 10.0, T_inf = 300.0)
_gas_air() = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))
_gas_film() = AmbientGasBC(_gas_air())
_gas_resist() = ConvectivePressureBC(_gas_air(); resistance = 5e7, flow = :mass)
_gas_direct() = AmbientGasBC(
    GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7));
    film = nothing,
)

# A start graded along the coordinate `s` of a position.
const _GAS_ξ = (s -> 450.0 - 1e4 * s, s -> 15.0 + 1e3 * s, s -> 0.5 + 20s, s -> 0.4)
_gas_problem(mesh, material, thermal, mass; coord = x -> x[end], kw...) = PyrolysisProblem(;
    mesh,
    material,
    bc_set = BoundaryConditionSet(; thermal, mass),
    T_initial = x -> 600.0 + 2e4 * coord(x),
    ξ_initial = [x -> f(coord(x)) for f in _GAS_ξ],
    tspan = (0.0, 1.0),
    kw...,
)

# A box of 6 × 4 cells, 4 cm by 1 cm, its columns sheared by `shear` degrees:
# the top heated and open through the analogy film, the left side open
# through a hydraulic resistance, the right side open to a reservoir in
# direct contact, the bottom adiabatic and impermeable (`mass` replaces the
# mass conditions, `material` the wood, under `orientation` where one is given).
function _gas_box(
    model;
    shear = 0.0,
    material = _gas_wood(model),
    orientation = nothing,
    mass = (
        top = _gas_film(),
        bottom = ImpermeableBC(),
        left = _gas_resist(),
        right = _gas_direct(),
    ),
)
    a = tand(shear)
    mesh = box_mesh(
        collect(range(0.0, 0.04; length = 7)),
        collect(range(0.0, 0.01; length = 5));
        transform = p -> SVector(p[1] + a * p[2], p[2]),
    )
    thermal = (
        top = _gas_heated(),
        bottom = AdiabaticBC(),
        left = _gas_side(),
        right = _gas_side(),
    )
    return _gas_problem(mesh, material, thermal, mass; orientation)
end

# `setup` on a fixed mesh with the messages it logs.
function _logged_setup(problem; kw...)
    logger = Test.TestLogger(min_level = Logging.Info)
    cp = with_logger(() -> setup(problem; use_ale = false, kw...), logger)
    return cp, [string(r.message) for r in logger.logs]
end
_orthogonality_reports(messages) = count(m -> occursin("K-orthogonal", m), messages)
_gas_kernel(cp) = find_kernel(GasTransportKernel, cp.def.kernels)
function _gas_report(cp)
    topo = cp.def.setup.topology
    boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    return gas_orthogonality(
        _gas_kernel(cp),
        cp.ws.derived,
        topo;
        exchanging = exchanging_faces(boundary, topo),
    )
end
function _setup_message(problem)
    try
        setup(problem; use_ale = false)
        return ""
    catch e
        return sprint(showerror, e)
    end
end

# On an isotropic material every flux direction is the face normal, so the
# defect of a box whose columns are sheared by α is α, at the faces between
# the columns and at the exchanging sides.
function _sheared_defect(model, α)
    cp, messages = _logged_setup(_gas_box(model; shear = α))
    r = _gas_report(cp)
    @test abs(r.largest - deg2rad(α)) <= 1e-12
    @test r.faces == 52
    @test _orthogonality_reports(messages) == 1
end

@testset "the K-orthogonality defect of a box sheared by $(α)° is the shear: $model" for model in
                                                                                         _GAS_MODELS,
    α in (0.3, 0.5, 0.99)

    _sheared_defect(model, α)
end

# Up to 1° the defect is reported once and the problem sets up; above it
# `setup` refuses, naming the face, its tag and the angle.
function _orthogonality_refusal(model)
    for α in (0.5, 0.99)
        _, messages = _logged_setup(_gas_box(model; shear = α))
        @test count(
            m -> occursin("the gas transport is K-orthogonal to within $(α)°", m),
            messages,
        ) == 1
    end
    for (α, face) in ((1.01, "the face 58 of :top"), (2.0, "the face 19 of :interior"))
        m = _setup_message(_gas_box(model; shear = α))
        @test occursin(
            "the mesh is not aligned with the gas transport: at $face the flux " *
            "direction K n lies $(α)° off the line the two-point flux is taken along " *
            "(at most 1° is accepted",
            m,
        )
    end
end

@testset "a box sheared by 1.01° or more is refused by name: $model" for model in
                                                                         _GAS_MODELS

    _orthogonality_refusal(model)
end

# The faces the report counts: every interior face between live cells and
# each boundary face under a reservoir, a hydraulic resistance or a pressure
# gradient; not an impermeable face, nor one under a prescribed species flux
# (whose flux is no two-point flux). 38 interior faces, 6 on top, 4 per side.
function _counted_faces()
    closed = ImpermeableBC()
    for (mass, faces) in (
        (
            (
                top = _gas_film(),
                bottom = closed,
                left = _gas_resist(),
                right = _gas_direct(),
            ),
            52,
        ),
        ((top = _gas_film(), bottom = closed, left = closed, right = closed), 44),
        (
            (
                top = _gas_film(),
                bottom = closed,
                left = MassFluxBC(fluxes = (gas = 1e-4,)),
                right = closed,
            ),
            44,
        ),
        (
            (
                top = NeumannPressureBC(
                    gradient = -1e5,
                    T = 320.0,
                    mole_fractions = (air = 1.0,),
                ),
                bottom = closed,
                left = closed,
                right = closed,
            ),
            44,
        ),
    )
        cp = setup(_gas_box(:darcy; mass); use_ale = false)
        @test _gas_report(cp).faces == faces
    end
end

@testset "the faces the K-orthogonality report counts" begin
    _counted_faces()
end

# An annulus of four rings of 24 cells between radii of 1 and 2 cm, open at
# both rings; `θ` the angles of its spokes, `material` under `orientation`.
function _gas_annulus(θ; material = _gas_wood(:darcy), orientation = nothing)
    r = collect(range(0.01, 0.02; length = 5))
    nr, nθ = length(r), length(θ)
    positions = [r[i] * SVector(cos(θ[j]), sin(θ[j])) for j = 1:nθ for i = 1:nr]
    id(i, j) = i + (mod1(j, nθ) - 1) * nr
    cells = [
        (id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1)) for j = 1:nθ for
        i = 1:(nr-1)
    ]
    mesh = cell_mesh(positions, cells; tag = (i, k, s) -> s == 0 ? :inner : :outer)
    return _gas_problem(
        mesh,
        material,
        (outer = _gas_heated(), inner = _gas_side()),
        (outer = _gas_film(), inner = _gas_film());
        coord = x -> norm(x) - 0.01,
        orientation,
    )
end

# The angles of the spokes of an annulus of equal spans, and of one whose
# spokes are moved alternately.
const _EQUAL_SPANS = [2π * (j - 1) / 24 for j = 1:24]
const _UNEQUAL_SPANS =
    [2π * (j - 1) / 24 + 0.004 * sin(6π * (j - 1) / 24) * (iseven(j) ? 1 : -1) for j = 1:24]

# The angle between the normal and the line of centres (the cell centre and
# the face centre at a boundary face) over the faces the report counts.
function _geometric_defect(cp)
    topo = cp.def.setup.topology
    g = cp.ws.derived.geometry
    exchanging = exchanging_faces(find_kernel(ThermalBoundaryKernel, cp.def.kernels), topo)
    worst = 0.0
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        nb == 0 && !exchanging[f] && continue
        d =
            nb == 0 ? g.face_center[f] - g.cell_center[o] :
            g.cell_center[nb] - g.cell_center[o]
        n = g.face_normal[f]
        e = d / norm(d)
        worst = max(worst, atan(norm(n - dot(n, e) * e), abs(dot(n, e))))
    end
    return worst
end

# On an annulus of equal spans every face's normal lies along its line of
# centres; on one whose spokes are moved alternately the defect is the
# mesh's own angle.
function _annulus_defect()
    cp = setup(_gas_annulus(_EQUAL_SPANS); use_ale = false)
    r = _gas_report(cp)
    @test r.largest <= 1e-12
    @test r.faces == 216
    cp = setup(_gas_annulus(_UNEQUAL_SPANS); use_ale = false)
    r = _gas_report(cp)
    @test 0.39 < rad2deg(r.largest) < 0.40
    @test abs(r.largest - _geometric_defect(cp)) <= 1e-12
end

@testset "the K-orthogonality defect of an annulus is its mesh's own" begin
    _annulus_defect()
end

# The material at the depth of the problems below: one conductivity per axis
# under an orientation (the material axes turned by `grain_along`), on a box
# of two columns 9 nodes high with the top heated and every other tag
# adiabatic; `exchange` opens the top through the analogy film, every other
# tag impermeable; without it no mass condition is named.
const _ZD = collect(range(0.0, 0.01; length = 9))
_axis_frame(a) =
    a == 1 ? grain_along(2; radial = 1) :
    a == 2 ? grain_along(1; radial = 2) : grain_along(3; radial = 1)
function _oriented_box(material; axis = 2, exchange = true)
    thermal = (
        top = _gas_heated(),
        bottom = AdiabaticBC(),
        left = AdiabaticBC(),
        right = AdiabaticBC(),
    )
    closed = ImpermeableBC()
    bc_set =
        exchange ?
        BoundaryConditionSet(;
            thermal,
            mass = (top = _gas_film(), bottom = closed, left = closed, right = closed),
        ) : BoundaryConditionSet(; thermal)
    return PyrolysisProblem(;
        mesh = box_mesh([0.0, 1.0, 2.0], _ZD),
        material,
        bc_set,
        orientation = _axis_frame(axis),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = [x -> f(x[2]) for f in _GAS_ξ],
        tspan = (0.0, 1.0),
    )
end
_axis_line(material, axis) = PyrolysisProblem(
    mesh = line_mesh(_ZD; material_axis = axis),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (top = _gas_heated(), bottom = AdiabaticBC()),
        mass = (top = _gas_film(), bottom = ImpermeableBC()),
    ),
    T_initial = z -> 600.0 + 2e4z,
    ξ_initial = collect(_GAS_ξ),
    tspan = (0.0, 1.0),
)

# Where gas moves under an orientation whose conductivity differs between the
# material's axes, the gas transport takes its coefficients along the face
# normal under the material's frames, with the top open or with no mass
# condition named (the pore channel is open, so gas moves inside), and the
# frames are aligned with the box, so nothing is reported; one conductivity
# law sets up with a gas kernel without frames and no K-orthogonality report;
# a line along each axis sets up with a gas kernel.
function _one_conductivity(model)
    for axis = 1:3
        for exchange in (true, false)
            cp, messages = _logged_setup(
                _oriented_box(_gas_wood(model; k_axes = true); axis, exchange),
            )
            @test _gas_kernel(cp).frames isa FaceFrames
            @test _orthogonality_reports(messages) == 0
        end
        cp, messages = _logged_setup(_oriented_box(_gas_wood(model); axis))
        @test _gas_kernel(cp) isa GasTransportKernel
        @test _gas_kernel(cp).frames === nothing
        @test _gas_report(cp).largest <= 1e-12
        @test _orthogonality_reports(messages) == 0
        cp = setup(_axis_line(_gas_wood(model; k_axes = true), axis); use_ale = false)
        @test _gas_kernel(cp) isa GasTransportKernel
    end
end

@testset "gas under an orientation whose conductivity differs between axes moves under the material's frames: $model" for model in
                                                                                                                          _GAS_MODELS

    _one_conductivity(model)
end

# States of a line of the wood above: its start; a mixed and a hot state; the
# start perturbed; every unknown negative; and a thin skeleton whose gas
# alternates between 300 and 0.3 kg/m³ from cell to cell, which drives the gas
# across each face fast enough, against a small conductivity, to take the
# gas transport's upwinding switch along every material axis.
function _line_states(@nospecialize(cp))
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
    return (;
        start = copy(cp.u0),
        mixed = cell(
            i -> 450.0 + 300.0i / n,
            i -> (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n, 0.3 + 0.2i / n, 0.2),
        ),
        hot = cell(i -> 950.0, i -> (300.0, 40.0, 1.0, 0.1)),
        perturbed = cp.u0 .* (1 .+ 0.2 .* sin.(1:length(cp.u0))),
        negative = cell(i -> -300.0 - i, i -> (-450.0, -15.0i, -0.5, -0.1)),
        driven = cell(
            i -> 450.0 + 300.0i / n,
            i -> (45.0, 6.0, isodd(i) ? 300.0 : 0.3, 0.2),
        ),
    )
end

# A line state as the state of the box of two columns above: box cell
# `c + 2 (l − 1)` holds line cell `l` in both columns. Each column holds the
# line's unit cross section, so the masses and the energy unknown copy
# unchanged in both forms.
function _columns(u1, @nospecialize(cp1), @nospecialize(cp2))
    L1, L2 = cp1.def.layout, cp2.def.layout
    u2 = zeros(state_length(L2))
    for l = 1:n_cells(L1), c = 1:2
        for j = 1:n_components(L1)
            u2[mass_index(L2, c + 2(l - 1), j)] = u1[mass_index(L1, l, j)]
        end
        u2[energy_index(L2, c + 2(l - 1))] = u1[energy_index(L1, l)]
    end
    return u2
end

function _rows_at(@nospecialize(cp), u)
    d = zeros(state_length(cp.def.layout))
    residual!(d, u, cp.def, 0.5, cp.ws)
    return d
end
_jacobian_at(@nospecialize(cp), u) =
    jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, 0.5)

# The largest difference of the box's rows from the line's over the mass rows
# of each component and the energy rows, each relative to its kind's largest
# line row; a kind whose line rows are all zero is zero on the box.
function _row_defect(d1, d2, L1, L2)
    worst = 0.0
    for j = 1:(n_components(L1)+1)
        row(L, i) = j <= n_components(L1) ? mass_index(L, i, j) : energy_index(L, i)
        a = [d1[row(L1, l)] for l = 1:n_cells(L1) for c = 1:2]
        b = [d2[row(L2, c + 2(l - 1))] for l = 1:n_cells(L1) for c = 1:2]
        s = maximum(abs, a)
        r = s == 0 ? (all(iszero, b) ? 0.0 : Inf) : maximum(abs.(a .- b)) / s
        worst = max(worst, r)
    end
    return worst
end

# With a conductivity per material axis and one transport law, gas moves
# under the frames: each side takes its coefficients, the conductivity of the
# upwinding switch included, along the face normal, so the box of two columns
# whose columns lie along a material axis equals the line along that axis,
# row for row to 1e-12 of each row kind's largest line row, at states where
# the upwinding switch is on at some face of the box (a positive Péclet
# excess).
function _per_axis_reduction(model, energy)
    material = _gas_wood(model; k_axes = true)
    for axis = 1:3
        cp1 = setup(_axis_line(material, axis); use_ale = false, energy_state = energy)
        cp2 = setup(_oriented_box(material; axis); use_ale = false, energy_state = energy)
        kernel = _gas_kernel(cp2)
        @test kernel.frames isa FaceFrames
        topo = cp2.def.setup.topology
        interior = [f for f = 1:n_faces(topo) if topo.faces[f].cells[2] != 0]
        worst, upwind = 0.0, 0
        for u1 in _line_states(cp1)
            d1 = _rows_at(cp1, u1)
            d2 = _rows_at(cp2, _columns(u1, cp1, cp2))
            r = _row_defect(d1, d2, cp1.def.layout, cp2.def.layout)
            @test r <= 1e-12
            worst = max(worst, r)
            upwind += count(
                f -> face_peclet(kernel, cp2.ws.derived, topo, f).diffusion > 0,
                interior,
            )
        end
        @test upwind > 0
        println(
            "the box against the line along axis $axis, $model, $energy form: ",
            "rows within $worst; faces upwind over the states: $upwind",
        )
    end
end

@testset "a conductivity per material axis with gas moving: the box equals the line along each axis: $model, $(energy) form" for model in
                                                                                                                                 _GAS_MODELS,
    energy in (:temperature, :enthalpy)

    _per_axis_reduction(model, energy)
end

# A closed pore channel moves no gas: no gas kernel, and the conduction takes
# the frames. The material's axes lie along the box's sides, so the box is
# K-orthogonal and the conduction and the thermal boundary take the two-point
# form under the frames, holding no held-face or mirror table.
function _closed_channel_oriented()
    for axis = 1:3
        problem = _oriented_box(
            _gas_wood(:lumped; k_axes = true, closed = true);
            axis,
            exchange = false,
        )
        cp = setup(problem; use_ale = false)
        @test _gas_kernel(cp) === nothing
        conduction = find_kernel(ConductionKernel, cp.def.kernels)
        @test conduction isa ConductionKernel{<:TwoPoint{<:FaceFrames},true,Nothing,Nothing}
        @test conduction.frames.frames.held === nothing
        @test find_kernel(ThermalBoundaryKernel, cp.def.kernels).frames ===
              conduction.frames
    end
end

@testset "a closed pore channel under an orientation conducts along its frames" begin
    _closed_channel_oriented()
end

# Whether gas moves is read on a line along the line's own axis: a material
# whose pore channel is closed along that axis and open along another builds
# no gas kernel.
function _line_closed_along_its_axis()
    for axis in (1, 2)
        along(v) = PerAxis(ntuple(a -> a == axis ? 0.0 : v, 3)...)
        wood = SolidComponent(
            :wood;
            ρ_intrinsic = 1500.0,
            ρ = 500.0,
            c = 1500.0,
            k = 0.15,
            ε = 0.9,
            λ = along(1e-5),
            κ = along(1e-13),
        )
        gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
        material = Material(
            name = :wood,
            components = (wood, gas),
            reactions = (),
            gas_transport = LumpedTransfer(),
        )
        problem = PyrolysisProblem(
            mesh = line_mesh(_ZD; material_axis = axis),
            material = material,
            bc_set = BoundaryConditionSet(
                thermal = (top = _gas_heated(), bottom = AdiabaticBC()),
                mass = (top = ImpermeableBC(), bottom = ImpermeableBC()),
            ),
            T_initial = z -> 300.0,
            ξ_initial = [z -> 500.0, z -> 0.4],
            tspan = (0.0, 1.0),
        )
        @test _gas_kernel(setup(problem; use_ale = false)) === nothing
    end
end

@testset "a line closed along its own axis builds no gas kernel" begin
    _line_closed_along_its_axis()
end

# ============================================================================
# The K-orthogonality of the gas transport under the material's frames
# ============================================================================

# A wood that chars whose two solids share the gas transfer coefficient `λ`
# and the permeability `κ`, each one law or a law per material axis, under
# `transport`.
function _laws_wood(λ, κ; transport = LumpedTransfer(), mixing = MaterialMixing())
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
        λ = λ,
        κ = κ,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        λ = λ,
        κ = κ,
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
        components = (wood, char, gas, air),
        reactions = (rxn,),
        gas_transport = transport,
        mixing = mixing,
    )
end

# The gas coefficients along material axis 1 `ρ` times those along the two
# others: under the lumped law the transfer coefficient alone, under the
# lumped law with Darcy flow the transfer coefficient and the permeability,
# under the dusty-gas law the permeability (whose capillary diameter sets the
# wall coefficients).
function _ratio_wood(model, ρ)
    along(v) = PerAxis(ρ * v, v, v)
    model === :lumped && return _laws_wood(along(1e-5), 0.0)
    model === :darcy && return _laws_wood(along(1e-6), along(1e-13))
    return _laws_wood(
        0.0,
        along(1e-13);
        transport = DustyGas(
            tortuosity = 2.0,
            D_ref = 2e-5,
            T_ref = 300.0,
            P_ref = 101325.0,
        ),
    )
end

# The frame turned by `θ` degrees about the axis normal to the plane.
_tilt(θ) = [cosd(θ) -sind(θ) 0.0; sind(θ) cosd(θ) 0.0; 0.0 0.0 1.0]

const _XF = collect(range(0.0, 0.04; length = 9))
const _ZF = collect(range(0.0, 0.01; length = 7))

# A box of 8 × 6 cells, 4 cm by 1 cm, under the orientation `Q`: the top
# heated, both sides convective, the three open through the analogy film; the
# bottom adiabatic and impermeable.
_framed_box(material, Q) = _gas_problem(
    box_mesh(_XF, _ZF),
    material,
    (top = _gas_heated(), bottom = AdiabaticBC(), left = _gas_side(), right = _gas_side()),
    (top = _gas_film(), bottom = ImpermeableBC(), left = _gas_film(), right = _gas_film());
    orientation = Q,
)

# A grain tilted by θ off the box's first direction whose coefficients along
# it are ρ times those across it: at a face whose normal is the box's second
# direction, the one the grain is nearly parallel to, `C n` lies
# atan((ρ − 1) sin θ cos θ/(ρ sin²θ + cos²θ)) off the normal, which is the
# line of centres; the faces across the grain lie closer to theirs. Under the
# dusty-gas law the wall coefficients go as the square root of the
# permeability, and the mobility's ratio ρ sets the largest defect.
_tilted_defect(ρ, θ) = atan((ρ - 1) * sind(θ) * cosd(θ) / (ρ * sind(θ)^2 + cosd(θ)^2))
function _tilted_grain(model)
    for (ρ, θ) in ((10.0, 0.08), (1000.0, 0.0005), (3.0, 0.3))
        cp, _ = _logged_setup(_framed_box(_ratio_wood(model, ρ), _tilt(θ)))
        @test _gas_kernel(cp).frames isa FaceFrames
        r = _gas_report(cp)
        @test abs(r.largest - _tilted_defect(ρ, θ)) <= 1e-10
        @test abs(cp.ws.derived.geometry.face_normal[r.face][2]) > 1 - 1e-12
        println(
            "a grain tilted by $(θ)° at a ratio of $ρ, $model: largest defect ",
            "$(r.largest) rad, off the closed form by $(r.largest - _tilted_defect(ρ, θ))",
        )
    end
end

@testset "the K-orthogonality defect of a tilted grain is the angle of its flux: $model" for model in
                                                                                             _GAS_MODELS

    _tilted_grain(model)
end

# The share of its conductance the two-point flux leaves out at each face that
# carries gas, face => share: `dropped_conductance` read with the cells beside
# the face alone live, which leaves that face the only one counted.
function _dropped_shares(cp)
    topo = cp.def.setup.topology
    ds = cp.ws.derived
    exchanging = exchanging_faces(find_kernel(ThermalBoundaryKernel, cp.def.kernels), topo)
    shares = Pair{Int,Float64}[]
    alone = true
    live = copy(ds.active)
    for f = 1:n_faces(topo)
        beside = [i for i in topo.faces[f].cells if i != 0]
        length(beside) == 2 || exchanging[f] || continue
        fill!(ds.active, false)
        ds.active[beside] .= true
        r = dropped_conductance(
            _gas_kernel(cp),
            ds,
            topo;
            exchanging = [g == f for g = 1:n_faces(topo)],
        )
        alone &= r.faces == 1
        push!(shares, f => r.largest)
    end
    copyto!(ds.active, live)
    @test alone
    r = dropped_conductance(_gas_kernel(cp), ds, topo; exchanging)
    @test r.faces == length(shares)
    @test r.largest == maximum(last, shares)
    return shares
end

# On a rectangular mesh the line of centres is the face normal. A grain that
# leaves the mesh's lines by ψ, with the coefficients c₁ along it and c₂ across
# it, drives (c₁ − c₂) sin ψ cos ψ along a face, whether the face lies across the
# grain or along it, so the share is that over c₁: the cells' own coefficients,
# the larger over the cells beside the face and over the Darcy mobility and the
# first gas's wall coefficient. The ratios are those the start's tolerance of 1°
# admits at each angle.
function _turned_grain_shares(model, ρ, ψ)
    cp, _ = _logged_setup(
        _gas_box(model; material = _ratio_wood(model, ρ), orientation = _tilt(ψ)),
    )
    kernel = _gas_kernel(cp)
    @test kernel.frames isa FaceFrames
    topo = cp.def.setup.topology
    share(c₁, c₂) = c₁ > 0 ? (c₁ - c₂) * sind(ψ) * cosd(ψ) / c₁ : 0.0
    closed_form(f) = maximum(i for i in topo.faces[f].cells if i != 0) do i
        c = axis_coefficients(kernel.frames, kernel, cp.ws.derived, i)
        max(share(c[1].mob, c[2].mob), share(c[1].K[1], c[2].K[1]))
    end
    across, along = Float64[], Float64[]
    largest = 0.0
    for (f, η) in _dropped_shares(cp)
        n = cp.ws.derived.geometry.face_normal[f]
        push!(abs(n[1]) > abs(n[2]) ? across : along, η - closed_form(f))
        largest = max(largest, η)
    end
    @test length(across) == 28
    @test length(along) == 24
    @test maximum(abs, across) <= 1e-12
    @test maximum(abs, along) <= 1e-12
    println(
        "a grain $(ψ)° off the box's lines at a ratio of $ρ, $model: largest share ",
        "$largest, off the closed form by $(maximum(abs, across)) on the faces across ",
        "the grain and $(maximum(abs, along)) on those along it; the flux direction ",
        "$(rad2deg(_gas_report(cp).largest))° off its line",
    )
end

@testset "the dropped conductance of a grain off a rectangular mesh's lines by ψ is (c₁ − c₂) sin ψ cos ψ/c₁ across and along it: $model, ratio $(ρ), ψ = $(ψ)°" for model in
                                                                                                                                                                     _GAS_MODELS,
    ρ in (1.01, 1.1),
    ψ in (1.0, 3.0, 10.0)

    _turned_grain_shares(model, ρ, ψ)
end

# A grain normal to the section leaves the two axes across it in the plane, whose
# coefficients are equal: the tensor conducts alike in every direction of the
# plane. The conductance the share is measured against is that of the first axis
# that has a part in the plane, so on a box sheared by α the share is tan α at
# every face, whatever the coefficients along the grain.
function _grain_across_the_section(model)
    cp, _ = _logged_setup(
        _gas_box(
            model;
            shear = 0.5,
            material = _ratio_wood(model, 100.0),
            orientation = grain_along(3; radial = 1),
        ),
    )
    @test _gas_kernel(cp).frames isa FaceFrames
    shares = last.(_dropped_shares(cp))
    @test length(shares) == 52
    @test all(η -> abs(η - tand(0.5)) <= 1e-12, shares)
    println(
        "a grain across the section of a box sheared by 0.5°, $model: shares ",
        "$(extrema(shares)), off tan 0.5° by at most ",
        "$(maximum(η -> abs(η - tand(0.5)), shares))",
    )
end

@testset "the dropped conductance divides by the conductance along the first axis in the section's plane: a grain across the section, $model" for model in
                                                                                                                                                  _GAS_MODELS

    _grain_across_the_section(model)
end

# The gas coefficients along the tangential axis of rings about the pith
# (material axis 3) `ρ` times those along the grain and the radius.
_ring_wood(ρ) = _laws_wood(PerAxis(1e-6, 1e-6, ρ * 1e-6), PerAxis(1e-13, 1e-13, ρ * 1e-13))
_rings(θ, material) = _gas_annulus(θ; material, orientation = rings_about((0.0, 0.0)))

# The direction of `C n` is the same at every state without frames, and under
# frames where every face's normal lies along an axis of each group of axes
# that share their laws or across the group: a grain along the box's first
# direction, rings about the centre of an annulus (its spokes radial, its
# ring faces chords normal to the radius at their centres); not a grain
# tilted off the box's directions.
function _steady_directions()
    _directed(cp) =
        steady_direction(_gas_kernel(cp), cp.ws.derived.geometry, cp.def.setup.topology)
    cp, _ = _logged_setup(_gas_box(:darcy; shear = 0.5))
    @test _gas_kernel(cp).frames === nothing
    @test _directed(cp)
    for problem in (
        _framed_box(_ratio_wood(:darcy, 10.0), grain_along(1; radial = 2)),
        _rings(_UNEQUAL_SPANS, _ring_wood(10.0)),
    )
        cp, _ = _logged_setup(problem)
        @test _gas_kernel(cp).frames isa FaceFrames
        @test _directed(cp)
    end
    cp, _ = _logged_setup(_framed_box(_ratio_wood(:darcy, 10.0), _tilt(0.08)))
    @test _gas_kernel(cp).frames isa FaceFrames
    @test !_directed(cp)
end

@testset "the flux direction is steady without frames and where the frames are aligned with the mesh" begin
    _steady_directions()
end

# The frames of a moving mesh turn with its faces, so the direction of `C n`
# changes with the state, on a slab too whose grain lies along the lines of its
# mesh, where the fixed mesh keeps it.
function _unsteady_direction()
    slab = _framed_box(_ratio_wood(:darcy, 10.0), grain_along(1; radial = 2))
    answer(cp) =
        steady_direction(_gas_kernel(cp), cp.ws.derived.geometry, cp.def.setup.topology)
    moving = with_logger(
        () -> setup(slab; use_ale = true, closure = :column),
        Logging.NullLogger(),
    )
    @test _gas_kernel(moving).frames isa ConvectedFrames
    @test answer(moving) === false
    fixed, _ = _logged_setup(slab)
    @test answer(fixed) === true
end

@testset "the flux direction is not steady under frames convected with the solid" begin
    _unsteady_direction()
end

# Rings about the centre of an annulus of equal spans lie along and across
# every face: at every ratio of the tangential coefficients to the radial
# ones the defect is a round-off angle, growing with the ratio. On an annulus
# of unequal spans it is the mesh's own angle at every ratio.
function _ring_ratios()
    for ρ in (1.0, 10.0, 100.0, 1000.0)
        cp, _ = _logged_setup(_rings(_EQUAL_SPANS, _ring_wood(ρ)))
        equal = _gas_report(cp).largest
        @test equal <= (ρ <= 100 ? 1e-12 : 1e-11)
        cp, _ = _logged_setup(_rings(_UNEQUAL_SPANS, _ring_wood(ρ)))
        r = _gas_report(cp)
        @test 0.39 < rad2deg(r.largest) < 0.40
        @test abs(r.largest - _geometric_defect(cp)) <= 1e-12
        println(
            "rings at a ratio of $ρ: equal spans $equal rad; unequal spans ",
            "$(rad2deg(r.largest))°, off the mesh's own by $(r.largest - _geometric_defect(cp)) rad",
        )
    end
end

@testset "the K-orthogonality defect of rings about an annulus's centre at every ratio" begin
    _ring_ratios()
end

# A gas coefficient zero along a material axis carries nothing along a normal
# that axis holds alone, and the side has no defect there: the annulus of
# equal spans under rings about its centre, closed along the tangent (the
# transfer coefficient and the permeability, or the permeability alone), and
# a box turned by 30° with its grain turned with it, closed across the grain,
# set up with a round-off defect. A grain tilted by 0.2° whose cross axes are
# closed carries its gas along the grain alone, 89.8° off the normal of the
# faces it nearly lies along: refused.
function _closed_axes()
    tangent(v) = PerAxis(v, v, 0.0)
    for material in
        (_laws_wood(tangent(1e-6), tangent(1e-13)), _laws_wood(1e-6, tangent(1e-13)))
        cp, _ = _logged_setup(_rings(_EQUAL_SPANS, material))
        @test _gas_report(cp).largest <= 1e-11
        println("rings closed along the tangent: $(_gas_report(cp).largest) rad")
    end
    across(v) = PerAxis(v, 0.0, v)
    turned = _gas_problem(
        box_mesh(
            collect(range(0.0, 0.04; length = 7)),
            collect(range(0.0, 0.01; length = 5));
            transform = p -> SVector(
                cosd(30) * p[1] - sind(30) * p[2],
                sind(30) * p[1] + cosd(30) * p[2],
            ),
        ),
        _laws_wood(across(1e-6), across(1e-13)),
        (
            top = _gas_heated(),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = _gas_side(),
        ),
        (
            top = _gas_film(),
            bottom = ImpermeableBC(),
            left = ImpermeableBC(),
            right = _gas_film(),
        );
        coord = x -> cosd(30) * x[2] - sind(30) * x[1],
        orientation = _tilt(30.0),
    )
    cp, _ = _logged_setup(turned)
    @test _gas_report(cp).largest <= 1e-11
    println("a turned box closed across the grain: $(_gas_report(cp).largest) rad")
    grain(v) = PerAxis(v, 0.0, 0.0)
    m = _setup_message(_framed_box(_laws_wood(grain(1e-6), grain(1e-13)), _tilt(0.2)))
    @test occursin("the mesh is not aligned with the gas transport: at the face", m)
    @test occursin("lies 89.8° off the line the two-point flux is taken along", m)
end

@testset "a gas coefficient zero along a material axis of an aligned mesh carries no defect" begin
    _closed_axes()
end

# ============================================================================
# The solve's end where the flux direction turns past the tolerance
# ============================================================================

const _ρ_AIR = 101325.0 * 0.029 / (8.31446261815324 * 300.0)

# A grain tilted by 0.1° whose permeability along it rises with temperature
# from twice that across it at 300 K to a hundred times at 600 K (`rising`),
# or stays at twice: the defect, 0.1° at the start, rises with the ratio as
# the top heats. Only the start and the end are saved. Both laws are one
# function of temperature, so the two decks share their compiled code.
function _rising_grain(; rising = true)
    rise = rising ? 98.0 : 0.0
    κ = PerAxis(
        T -> 1e-13 * (2.0 + rise * clamp((T - 300.0) / 300.0, 0.0, 1.0)),
        1e-13,
        1e-13,
    )
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
        λ = 1e-6,
        κ = κ,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        λ = 3e-6,
        κ = κ,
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
    material = Material(
        name = :wood,
        components = (wood, char, gas, air),
        reactions = (rxn,),
        gas_transport = LumpedTransfer(),
    )
    return PyrolysisProblem(
        orientation = _tilt(0.1),
        mesh = box_mesh(_XF, _ZF),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = _gas_heated(),
                bottom = AdiabaticBC(),
                left = _gas_side(),
                right = _gas_side(),
            ),
            mass = (
                top = _gas_film(),
                bottom = ImpermeableBC(),
                left = _gas_film(),
                right = _gas_film(),
            ),
        ),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0, x -> _ρ_AIR * (1 - 500.0 / 1500.0)],
        tspan = (0.0, 20.0),
        output_times = [0.0, 20.0],
    )
end

# The defect is read at every accepted step, not at the saved states alone:
# the solve ends before 1 s of its 20 s, with the warning naming the face, and
# the end's state is saved with its defect above 1°. At a constant ratio the
# defect stays at its start and the solve runs to its end.
function _misaligned_end(energy)
    logger = Test.TestLogger(min_level = Logging.Warn)
    sol = with_logger(
        () -> solve(_rising_grain(); use_ale = false, reltol = 1e-6, energy_state = energy),
        logger,
    )
    ended = filter(
        m -> occursin(
            r"where the gas transport's flux direction lies [0-9.]+° off the line of the two-point flux at the face \d+ \(:misaligned; at most 1° is accepted\)",
            m,
        ),
        [string(r.message) for r in logger.logs],
    )
    @test length(ended) == 1
    @test sol.retcode === :Terminated
    @test sol.outcome === :misaligned
    @test sol.t[end] < 1.0
    @test maximum(sol.gas.orthogonality) > deg2rad(1)
    println(
        "the end at :misaligned, $energy form: t = $(sol.t[end]) s, defect ",
        "$(rad2deg(maximum(sol.gas.orthogonality)))°; ",
        join(ended, " | "),
    )
    sol = with_logger(
        () -> solve(
            _rising_grain(rising = false);
            use_ale = false,
            reltol = 1e-6,
            energy_state = energy,
        ),
        Logging.NullLogger(),
    )
    @test sol.retcode === :Success
    @test sol.outcome === :none
    @test sol.t[end] == 20.0
end

@testset "the solve ends at :misaligned where the flux direction turns past 1°: $(energy) form" for energy in
                                                                                                    (
    :temperature,
    :enthalpy,
)
    _misaligned_end(energy)
end

# ============================================================================
# Gas transport on a moving mesh
# ============================================================================

# `run()` throws an `ArgumentError`; its message.
function _refusal(run)
    caught = try
        run()
        nothing
    catch e
        e
    end
    @test caught isa ArgumentError
    return caught === nothing ? "" : sprint(showerror, caught)
end

# The wood of `_gas_box` under Darcy flow, without its reaction.
_unreacting_gas_wood() = Material(
    name = :wood,
    components = _gas_wood(:darcy).components,
    gas_transport = LumpedTransfer(),
)

# Hexahedra 2 × 2 × 3 (2 cm × 2 cm × 1 cm): the top heated and open through the
# film, the left side convective and open through a resistance, the others closed.
_gas_hexahedra() = _gas_problem(
    box_mesh(
        collect(range(0.0, 0.02; length = 3)),
        collect(range(0.0, 0.02; length = 3)),
        collect(range(0.0, 0.01; length = 4)),
    ),
    _gas_wood(:darcy),
    (top = _gas_heated(), left = _gas_side(), bottom = AdiabaticBC()),
    (top = _gas_film(), left = _gas_resist(), bottom = ImpermeableBC()),
)

# Gas moves on a slab the column closure moves, the closure of a box that names
# none.
function _gas_on_a_moving_slab(energy)
    problem = _gas_box(:darcy)
    moved(; options...) = with_logger(
        () -> setup(problem; energy_state = energy, use_ale = true, options...),
        Logging.NullLogger(),
    )
    named, unnamed = moved(closure = :column), moved()
    for cp in (named, unnamed)
        @test is_moving(cp.def.layout)
        @test _gas_kernel(cp) isa GasTransportKernel
    end
    @test unnamed.def.closure isa PotentialClosure{BitVector,Nothing}
    @test unnamed.def.closure.free == named.def.closure.free
end

# What gas on a moving mesh is refused for, by `setup` and by `solve`: the
# potential closure, named on a mesh that declares its columns or the default of
# one that declares none (an annulus of equal spans, aligned with the gas
# transport); a prescribed mesh velocity, over a material that does not react, as
# one moving through a solid at rest needs; three dimensions, under either closure.
function _moving_gas_refused(energy)
    column =
        "gas transport on a moving mesh is supported under the column closure alone " *
        "(closure = :column, on a mesh that declares its columns)"
    velocity =
        "gas transport under a prescribed mesh velocity is a line's: the mesh has 2 " *
        "dimensions"
    dimensions =
        "gas transport on a moving mesh needs a line or a mesh of two dimensions: the " *
        "mesh has 3 dimensions"
    at_rest = PrescribedCorrection((x, t) -> zero(x))
    members = (
        ("the potential closure named", _gas_box(:darcy), (closure = :potential,), column),
        ("a mesh without columns", _gas_annulus(_EQUAL_SPANS), (;), column),
        (
            "a prescribed mesh velocity",
            _gas_box(:darcy; material = _unreacting_gas_wood()),
            (correction = at_rest,),
            velocity,
        ),
        ("hexahedra", _gas_hexahedra(), (;), dimensions),
        (
            "hexahedra, the column closure named",
            _gas_hexahedra(),
            (closure = :column,),
            dimensions,
        ),
        (
            "hexahedra, the potential closure named",
            _gas_hexahedra(),
            (closure = :potential,),
            dimensions,
        ),
    )
    @testset "$name" for (name, problem, options, phrase) in members
        for run in (setup, solve)
            message = _refusal() do
                run(problem; energy_state = energy, use_ale = true, options...)
            end
            @test occursin(phrase, message)
        end
    end
end

@testset "gas transport on a moving mesh: accepted under the column closure on two dimensions, refused under the potential closure, under a prescribed mesh velocity and on hexahedra: $(energy) form" for energy in
                                                                                                                                                                                                           (
    :temperature,
    :enthalpy,
)
    _gas_on_a_moving_slab(energy)
    _moving_gas_refused(energy)
end

# A slab of 20 × 4 cells, 10 cm by 2 cm, of an inert wood in air at 300 K,
# impermeable below and in direct contact with air on its three other sides: the
# permeability alone carries gas, `ρ` times as large along the grain as across it,
# the grain turned by `ψ` degrees off the mesh's rows.
function _turned_slab(ρ, ψ)
    T, P = 300.0, 101325.0
    ρ_bulk, ρ_intrinsic = 200.0, 1500.0
    wood = SolidComponent(
        :wood;
        ρ_intrinsic,
        ρ = ρ_bulk,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
        λ = 0.0,
        κ = PerAxis(ρ * 1e-13, 1e-13, 1e-13),
    )
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    contact =
        AmbientGasBC(GasReservoir(; P, T, mole_fractions = (air = 1.0,)); film = nothing)
    adiabatic = AdiabaticBC()
    return PyrolysisProblem(
        mesh = box_mesh(range(0.0, 0.10; length = 21), range(0.0, 0.02; length = 5)),
        material = Material(
            name = :wood,
            components = (wood, air),
            gas_transport = LumpedTransfer(),
            gas_viscosity = 2e-5,
        ),
        orientation = _tilt(ψ),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = adiabatic,
                bottom = adiabatic,
                left = adiabatic,
                right = adiabatic,
            ),
            mass = (
                top = contact,
                bottom = ImpermeableBC(),
                left = contact,
                right = contact,
            ),
        ),
        T_initial = x -> T,
        ξ_initial = [x -> ρ_bulk, x -> _ρ_AIR * (1 - ρ_bulk / ρ_intrinsic)],
        tspan = (0.0, 1.0),
    )
end

# A moving mesh carries gas from a start whose flux direction lies along the line
# the two-point flux is taken along, as a fixed one does: a grain turned off the
# mesh's lines is refused with the angle of its flux at the top, on the moving
# mesh with what its start needs.
function _turned_grain_refused(ρ, ψ)
    slab = _turned_slab(ρ, ψ)
    angle = round(rad2deg(_tilted_defect(ρ, ψ)); sigdigits = 4)
    text = Regex(
        "the mesh is not aligned with the gas transport: at the face \\d+ of :top the " *
        "flux direction K n lies \\Q$(angle)\\E° off the line the two-point flux is " *
        "taken along \\(at most 1° is accepted; mean [0-9.]+° over 164 faces\\)",
    )
    clause =
        "; a moving mesh carries gas from a start that meets this, its rows normal to " *
        "its columns and the grain along either"
    moving = _refusal(() -> setup(slab; use_ale = true, closure = :column))
    @test occursin(text, moving)
    @test endswith(moving, clause)
    fixed = _refusal(() -> setup(slab; use_ale = false))
    @test occursin(text, fixed)
    @test !occursin("a moving mesh", fixed)
end

@testset "a grain turned off the mesh lines is refused at the start on a moving mesh: ψ = $(ψ)°, ratio $(ρ)" for ψ in
                                                                                                                 (
        1.0,
        3.0,
        10.0,
    ),
    ρ in (1e2, 1e3, 1e4)

    _turned_grain_refused(ρ, ψ)
end

# ============================================================================
# The frames across a face where gas moves
# ============================================================================

# Wood with a conductivity per axis and air in its pores, its transfer
# coefficient `λ` the same along every axis (zero closes the pore channel),
# under `orientation`, every tag convective.
function _jump_problem(orientation; λ = 1e-6, mesh = box_mesh(_XF, _ZF))
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = PerAxis(0.35, 0.15, 0.12),
        ε = 0.9,
        λ = λ,
    )
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    material = Material(
        name = :wood,
        components = (wood, air),
        reactions = (),
        gas_transport = LumpedTransfer(),
    )
    thermal = (;
        (
            tag => ConvectiveBC(h = 10.0, T_inf = 300.0) for
            tag in boundary_tags(mesh.topology)
        )...
    )
    return PyrolysisProblem(;
        orientation,
        mesh,
        material,
        bc_set = BoundaryConditionSet(; thermal),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 500.0, x -> 0.5],
        tspan = (0.0, 1.0),
    )
end

# Two layers, the grain along the box's first direction in the left half and
# turned by θ in the right.
_layers(θ) = x -> x[1] < 0.02 ? _tilt(0.0) : _tilt(θ)

# One frame per face is shared by its two cells: where gas moves, a frame that
# turns by more than 50° between the two cells of a face is refused, naming
# the face; steps up to 49° and a ring field about the pith on 12 and 8 cells
# around (30° and 45° per cell) set up, on 7 (51.4°) refused. With no gas
# moving the frames are not checked across faces.
function _frame_jumps()
    turned =
        r"the orientation turns by more than 50° between the two cells of the face \d+: "
    for θ in (51.0, 60.0, 90.0)
        @test occursin(turned, _setup_message(_jump_problem(_layers(θ))))
    end
    for θ in (30.0, 45.0, 49.0)
        @test _setup_message(_jump_problem(_layers(θ))) == ""
    end
    for (n, accepted) in ((12, true), (8, true), (7, false))
        mesh = annulus_mesh([0.01, 0.015, 0.02], n)
        m = _setup_message(_jump_problem(rings_about((0.0, 0.0)); mesh))
        @test accepted ? m == "" : occursin(turned, m)
    end
    @test _setup_message(_jump_problem(_layers(90.0); λ = 0.0)) == ""
end

@testset "where gas moves the orientation turns by at most 50° across a face" begin
    _frame_jumps()
end

# ============================================================================
# The transport support along the material axes
# ============================================================================

# Wood that chars, the permeabilities mixed in series, the char's transfer
# coefficient and permeability per material axis and zero along axis `a`
# (open along every axis for `a = 0`).
function _series_wood(a)
    along(v) = PerAxis(ntuple(b -> b == a ? 0.0 : b * v, 3)...)
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
        λ = 1e-5,
        κ = 1e-13,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.1,
        ε = 0.9,
        λ = along(1e-5),
        κ = along(1e-12),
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
        components = (wood, char, gas, air),
        reactions = (rxn,),
        gas_transport = LumpedTransfer(),
        mixing = MaterialMixing(κ = MixingSpec(SERIES)),
    )
end

const _SERIES_ξ = [x -> 500.0, x -> 0.0, x -> 0.0, x -> 0.4]

# A box of three columns, 12 mm by 1 cm, under a grain along its first
# direction (material axes 1 and 2 in its plane, axis 3 normal to it): the top
# and the right side heated and open, the others adiabatic and impermeable.
_series_box(material) = PyrolysisProblem(
    orientation = grain_along(1; radial = 2),
    mesh = box_mesh(collect(range(0.0, 0.012; length = 4)), _ZD),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _gas_heated(),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = _gas_heated(),
        ),
        mass = (
            top = _gas_film(),
            bottom = ImpermeableBC(),
            left = ImpermeableBC(),
            right = _gas_film(),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> f(x[2]) for f in _SERIES_ξ],
    tspan = (0.0, 1.0),
)
_series_line(material, axis) = PyrolysisProblem(
    mesh = line_mesh(_ZD; material_axis = axis),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (top = _gas_heated(), bottom = AdiabaticBC()),
        mass = (top = _gas_film(), bottom = ImpermeableBC()),
    ),
    T_initial = z -> 600.0 + 2e4z,
    ξ_initial = _SERIES_ξ,
    tspan = (0.0, 1.0),
)

# The char a series barrier closes can appear in every cell, so the support of
# the permeability changes along an axis the char closes: checked along each
# material axis with a part in the mesh's plane, the message naming the axis.
# Axis 3, normal to the plane, carries no flux at any face and is not checked;
# a line along an axis the char leaves open sets up.
function _support_along_axes()
    for a = 1:3
        m = _setup_message(_series_box(_series_wood(a)))
        if a == 3
            @test m == ""
        else
            @test occursin("active series κ channel can change support", m)
            @test endswith(m, "(along material axis $a)")
        end
        for b = 1:3
            b == a && continue
            @test _setup_message(_series_line(_series_wood(a), b)) == ""
        end
    end
end

@testset "the transport support is checked along each material axis in the mesh's plane" begin
    _support_along_axes()
end

# A reacting state: in every other cell two fifths of the wood charred, with
# a little gas.
function _charred(@nospecialize(cp))
    L = cp.def.layout
    u = copy(cp.u0)
    for i = 1:2:n_cells(L)
        u[mass_index(L, i, 2)] = 0.3 * u[mass_index(L, i, 1)]
        u[mass_index(L, i, 1)] *= 0.6
        u[mass_index(L, i, 3)] += 1e-3 * u[mass_index(L, i, 1)]
    end
    return u
end

# The weight of axis 3 is zero at every face of the box, so the char closed
# along it gives the residual and the coloured Jacobian of the char open along
# it, equal in every entry, at the start and at a reacting state.
function _closed_normal_to_the_plane(energy)
    closed = setup(_series_box(_series_wood(3)); use_ale = false, energy_state = energy)
    opened = setup(_series_box(_series_wood(0)); use_ale = false, energy_state = energy)
    @test closed.u0 == opened.u0
    for u in (closed.u0, _charred(closed))
        @test _rows_at(closed, u) == _rows_at(opened, u)
        @test _jacobian_at(closed, u) == _jacobian_at(opened, u)
    end
end

@testset "a char closed along the axis normal to the plane leaves the rows and the Jacobian: $(energy) form" for energy in
                                                                                                                 (
    :temperature,
    :enthalpy,
)
    _closed_normal_to_the_plane(energy)
end

# One span of a 60° sector between 1 cm and 2 cm, the grain along its middle
# ray, the rays symmetry faces (or, with `symmetry = false`, adiabatic and
# impermeable): every face that carries heat, and gas where `gas`, is
# K-orthogonal, so the conduction takes its two-point form, but a ray's normal
# is no principal direction of the material's frame there.
function _grain_sector(gas; symmetry = true)
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = PerAxis(0.35, 0.12, 0.12),
        ε = 0.9,
        λ = gas ? 1e-6 : 0.0,
    )
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    sides = (
        outer = ConvectiveBC(h = 10.0, T_inf = 900.0),
        inner = ConvectiveBC(h = 10.0, T_inf = 300.0),
    )
    return PyrolysisProblem(
        orientation = grain_along(1; radial = 2),
        mesh = sector_mesh(range(0.01, 0.02; length = 5), range(-π / 6, π / 6; length = 2)),
        material = Material(
            name = :wood,
            components = (wood, air),
            reactions = (),
            gas_transport = LumpedTransfer(),
        ),
        bc_set = symmetry ?
                 BoundaryConditionSet(thermal = sides, symmetry = (:start, :stop)) :
                 BoundaryConditionSet(thermal = sides),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 500.0, x -> 0.5],
        tspan = (0.0, 100.0),
    )
end

@testset "a symmetry face whose normal is no principal direction of the material is refused in the two-point form" begin
    refusal = ArgumentError(
        "the face 3 of :start takes the mirror datum, but its normal is not a " *
        "principal direction of the material's frame there",
    )
    for gas in (false, true)
        @testset "gas moves: $gas" begin
            @test Pyrolysis.Integration.gas_can_move(_grain_sector(gas)) == gas
            cp = setup(_grain_sector(gas; symmetry = false); use_ale = false)
            conduction = Pyrolysis.Kernels.find_kernel(
                Pyrolysis.Kernels.ConductionKernel,
                cp.def.kernels,
            )
            @test conduction isa
                  Pyrolysis.Kernels.ConductionKernel{<:Pyrolysis.Kernels.TwoPoint}
            @test_throws refusal setup(_grain_sector(gas); use_ale = false)
        end
    end
end

# ============================================================================
# The mirror datum where the gas transport coefficients differ between axes
# ============================================================================

# The box of 8 × 6 cells under the orientation `Q`, its left and right sides
# symmetry faces (with `symmetry = false`, adiabatic and impermeable): the top
# heated and open through the analogy film, the bottom adiabatic and
# impermeable.
function _mirrored_box(material, Q; symmetry = true)
    thermal = (top = _gas_heated(), bottom = AdiabaticBC())
    mass = (top = _gas_film(), bottom = ImpermeableBC())
    bc_set =
        symmetry ? BoundaryConditionSet(; thermal, mass, symmetry = (:left, :right)) :
        BoundaryConditionSet(;
            thermal = (; thermal..., left = AdiabaticBC(), right = AdiabaticBC()),
            mass = (; mass..., left = ImpermeableBC(), right = ImpermeableBC()),
        )
    return PyrolysisProblem(;
        orientation = Q,
        mesh = box_mesh(_XF, _ZF),
        material,
        bc_set,
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = [x -> f(x[2]) for f in _GAS_ξ],
        tspan = (0.0, 1.0),
    )
end

# The conductivity is one law along every axis, so the conduction takes no
# frames; the gas transport coefficients along the grain are three times
# those across it, so the plane of a symmetry face is a symmetry of the
# problem only where its normal is a principal direction of their tensors.
# Under a grain tilted by 0.3° every face that carries gas lies within 1° of
# K-orthogonality (0.6°), and the sides lie 0.3° off the grain: the first face
# of a side is refused by name. The box sets up with the sides not symmetry
# faces, with the grain along the box's first direction, and with gas laws
# that are one along every axis under the same tilt.
function _mirror_gas_laws(model)
    topo = box_mesh(_XF, _ZF).topology
    f = findfirst(face -> face.tag in (:left, :right), topo.faces)
    refusal = ArgumentError(
        "the face $f of :$(topo.faces[f].tag) takes the mirror datum, but its normal " *
        "is not a principal direction of the material's frame there for the gas " *
        "transport coefficients",
    )
    anisotropic = _ratio_wood(model, 3.0)
    @test_throws refusal setup(_mirrored_box(anisotropic, _tilt(0.3)); use_ale = false)
    cp = setup(_mirrored_box(anisotropic, _tilt(0.3); symmetry = false); use_ale = false)
    @test _gas_kernel(cp).frames isa FaceFrames
    @test _setup_message(_mirrored_box(anisotropic, _tilt(0.0))) == ""
    @test _setup_message(_mirrored_box(_ratio_wood(model, 1.0), _tilt(0.3))) == ""
end

@testset "a symmetry face whose normal is no principal direction of the gas transport coefficients is refused: $model" for model in
                                                                                                                           _GAS_MODELS

    _mirror_gas_laws(model)
end

# ============================================================================
# The end of the transport domain along each material axis
# ============================================================================

using Pyrolysis.Integration: domain_margin

const _DOMAIN_END = 1e-3

# A solid that turns into gas at 1/s whatever its temperature (no depletion
# limiter: the rate is the bare first-order law down to the domain's end), an
# inert liquid whose permeability is zero along material axis `closed` and
# that declares no transfer coefficient, so that it is part of the transport
# matrix along the two other axes alone, and the gas, under the dusty-gas law
# with an explicit pore diameter (the capillary one is refused where a
# permeability is zero along an axis).
function _liquid_matrix(closed)
    solid = SolidComponent(:solid; ρ = 100.0, φ = 0.3, c = 1000.0, k = 0.2, κ = 1e-11)
    liquid = LiquidComponent(
        :liquid;
        ρ = 1000.0,
        c = 2000.0,
        k = 0.2,
        κ = PerAxis(ntuple(a -> a == closed ? 0.0 : 1e-11, 3)...),
    )
    gas = GaseousComponent(:volatiles; M = 0.07, c = 2000.0, k = 0.03)
    return Material(
        name = :matrix,
        components = (solid, liquid, gas),
        reactions = (Reaction(:decomp, 1 => 3; A = 1.0, E = 0.0, h = 0.0),),
        depletion_limiter = DepletionLimiter(enabled = false),
        gas_transport = DustyGas(
            tortuosity = 2.0,
            D_ref = 2e-5,
            T_ref = 300.0,
            P_ref = 101325.0,
            pore_diameter = 1e-5,
            blend = (1e-4, _DOMAIN_END),
        ),
    )
end

const _SQUARE = collect(range(0.0, 0.01; length = 3))
_corner(x) = x[1] > 0.005 && x[2] > 0.005

# A square of 2 × 2 cells, 1 cm across, at 500 K under a grain along its first
# direction: every face adiabatic but the top, convective at the start's
# temperature and open to the gas through the analogy film; every other face
# impermeable. The top right cell starts with its solid at `start` times
# blend[2] of the occupancy, the others at ten times; the liquid holds a
# twentieth of each cell and the pore gas is at atmospheric pressure.
function _liquid_square(closed; start = 1.5)
    solid(x) = (_corner(x) ? start : 10.0) * _DOMAIN_END * 100.0
    pores(x) = 1 - 0.7 * solid(x) / 100.0 - 0.05
    reservoir = GasReservoir(P = 101325.0, T = 500.0, mole_fractions = (volatiles = 1.0,))
    return PyrolysisProblem(
        orientation = grain_along(1; radial = 2),
        mesh = box_mesh(_SQUARE, _SQUARE),
        material = _liquid_matrix(closed),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = ConvectiveBC(h = 10.0, T_inf = 500.0),
                bottom = AdiabaticBC(),
                left = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
            mass = (
                top = AmbientGasBC(reservoir),
                bottom = ImpermeableBC(),
                left = ImpermeableBC(),
                right = ImpermeableBC(),
            ),
        ),
        T_initial = x -> 500.0,
        ξ_initial = [
            solid,
            x -> 50.0,
            x -> 101325.0 * 0.07 * pores(x) / (8.31446261815324 * 500.0),
        ],
        tspan = (0.0, 1.0),
        output_times = [0.0, 1.0],
    )
end
_corner_cell() =
    findfirst(_corner, Pyrolysis.Problem.cell_centers(box_mesh(_SQUARE, _SQUARE)))

# Each material axis mixes the gas coefficients over the components that take
# part in its matrix, so the domain ends where it ends along any axis. The
# liquid closed along axis 2 takes part along axis 1, the axis the problem
# sets up along, and not along axis 2, where the occupancy is the solid's
# alone: the top right cell, its solid at 1.5 times blend[2] and decaying as
# exp(−t), leaves the domain at t = ln 1.5 along axis 2 while along axis 1 its
# occupancy stays above 0.05. The margin at the start is that along axis 2,
# and the solve ends at the crossing (to the integration's tolerance: 1.3e-10
# s off in both forms), the warning naming the cell and its occupancy along
# axis 2, the saved state on the side inside. The liquid closed along axis 1
# ends the solve the same way.
function _domain_end_along_axes(energy)
    corner = _corner_cell()
    for closed in (2, 1)
        problem = _liquid_square(closed)
        cp = setup(problem; use_ale = false, energy_state = energy)
        margin, cell = domain_margin(DomainCheck(cp), cp.u0)
        @test cell == corner
        @test abs(margin - 0.5) <= 1e-9
        logger = Test.TestLogger(min_level = Logging.Warn)
        sol = with_logger(() -> integrate(cp), logger)
        messages = [string(r.message) for r in logger.logs]
        ended = [
            match(
                r"the solve ends at t = .*, where cell (\d+) leaves its transport domain \(matrix_exhausted\): matrix occupancy (\S+) ",
                m,
            ) for m in messages
        ]
        @test length(ended) == 1 && only(ended) !== nothing
        if length(ended) == 1 && only(ended) !== nothing
            @test parse(Int, only(ended)[1]) == corner
            @test _DOMAIN_END <= parse(Float64, only(ended)[2]) <= _DOMAIN_END * (1 + 1e-9)
        end
        @test sol.retcode === :Terminated
        @test sol.outcome === :matrix_exhausted
        @test abs(sol.t[end] - log(1.5)) <= 1e-6
        q = snapshot(sol, length(sol.t)).ξ[1, corner] / 100.0
        @test _DOMAIN_END <= q <= _DOMAIN_END * (1 + 1e-9)
        println(
            "the liquid closed along axis $closed, $energy form: the end at t = ",
            "$(sol.t[end]) s (ln 1.5 = $(log(1.5))), solid occupancy $q; ",
            join(messages, " | "),
        )
    end
end

@testset "the solve ends where the transport domain ends along any material axis: $(energy) form" for energy in
                                                                                                      (
    :temperature,
    :enthalpy,
)
    _domain_end_along_axes(energy)
end

# A cell that starts outside the domain along a material axis is refused by
# name, along that axis, though it lies inside along the axis the problem sets
# up along; outside along that axis itself it is refused as on a line.
function _domain_start_along_axes()
    corner = _corner_cell()
    axis2 = match(
        r"cell (\d+): matrix_exhausted along material axis 2, matrix occupancy (\S+), skeletal occupancy \S+; supply applicable endpoint data or stay in the declared matrix domain",
        _setup_message(_liquid_square(2; start = 0.5)),
    )
    @test axis2 !== nothing
    if axis2 !== nothing
        @test parse(Int, axis2[1]) == corner
        @test abs(parse(Float64, axis2[2]) - 0.5 * _DOMAIN_END) <= 1e-15
    end
    axis1 = match(
        r"cell (\d+): matrix_exhausted, matrix occupancy (\S+),",
        _setup_message(_liquid_square(1; start = 0.5)),
    )
    @test axis1 !== nothing
    if axis1 !== nothing
        @test parse(Int, axis1[1]) == corner
        @test abs(parse(Float64, axis1[2]) - 0.5 * _DOMAIN_END) <= 1e-15
    end
    @test _setup_message(_liquid_square(2; start = 1.5)) == ""
end

@testset "a cell that starts outside the transport domain along a material axis is refused" begin
    _domain_start_along_axes()
end

# The liquid closed along material axis 3 alone, the depth of the planar
# section under `grain_along(1; radial = 2)`: that axis has no part in the
# mesh's directions at any face, its coefficients enter no flux, and the
# domain is not read along it. Along both axes of the plane the liquid is part
# of the matrix and holds a twentieth of each cell, so the top right cell,
# which ends the solve at ln 1.5 where the liquid is closed along an axis of
# the plane, stays inside its domain: the margin at the start is
# (0.05 + 1.5 blend[2] − blend[2])/blend[2] = 50.5, read along axis 1 alone,
# and the solve runs to the end of its span without a warning, the solid
# decaying as exp(−t) past blend[2].
function _domain_out_of_plane(energy)
    corner = _corner_cell()
    cp = setup(_liquid_square(3); use_ale = false, energy_state = energy)
    check = DomainCheck(cp)
    @test length(check.materials) == 1
    margin, cell = domain_margin(check, cp.u0)
    @test cell == corner
    @test abs(margin - 50.5) <= 1e-9
    logger = Test.TestLogger(min_level = Logging.Warn)
    sol = with_logger(() -> integrate(cp), logger)
    @test isempty(logger.logs)
    @test sol.retcode === :Success
    @test sol.t[end] == 1.0
    q = snapshot(sol, length(sol.t)).ξ[1, corner] / 100.0
    @test isapprox(q, 1.5 * _DOMAIN_END * exp(-1.0); rtol = 1e-6)
end

@testset "the transport domain is not read along a material axis normal to the plane: $(energy) form" for energy in
                                                                                                          (
    :temperature,
    :enthalpy,
)
    _domain_out_of_plane(energy)
end

@testset "a cell outside the transport domain only along a material axis normal to the plane sets up" begin
    @test _setup_message(_liquid_square(3; start = 0.5)) == ""
end
