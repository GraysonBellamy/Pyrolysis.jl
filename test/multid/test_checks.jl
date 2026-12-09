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
    @testset "the balance rows of a single column" begin
        cp = setup(
            _slab(_wood(); nx = 1, transform = identity);
            energy_state = energy,
            use_ale = true,
            closure = :balance,
        )
        L = cp.def.layout
        cl = cp.def.closure
        check = DomainCheck(cp)
        u = copy(cp.u0)
        for i = 1:n_cells(L)
            u[energy_index(L, i)] *= 1.05 + 0.02 * sin(i)
        end
        consistent_state!(u, cp.def, cp.ws, 0.5)
        @test _scaled(check, u) <= 1
        # One balance row: the velocity of the nodes the cell adds, ties kept.
        k = cl.order[3]
        new = [cl.row_node[k]; [nd for (nd, leader) in cl.ties if leader == cl.row_node[k]]]
        @test length(new) == 2
        v = copy(u)
        for nd in new
            row = velocity_index(L, nd, 2)
            v[row] += 100 * cp.abstol[velocity_index(L, cl.row_node[k], 2)]
        end
        @test _scaled(check, v) > 1
        # One tie, one pinned node, one lateral component.
        tied = first(cl.ties)[1]
        for (nd, c) in ((tied, 2), (first(cl.pinned), 2), (n_nodes(L), 1))
            v = copy(u)
            row = velocity_index(L, nd, c)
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
    # Integrated, the solve fails on the fold with that outcome.
    sol = @test_logs (:warn, r"invalid_cell: cell 4 is not valid") match_mode = :any solve(
        problem;
        use_ale = true,
        correction = PrescribedCorrection(centre),
    )
    @test sol.retcode !== :Success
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

@testset "the thickness stop on a mesh of two dimensions" begin
    # A box whose rows are 1, 2, 3 and 4 mm tall, compressed along its height
    # at the rate α: every cell's height falls as exp(−α t), the bottom row's
    # reaching half its own at ln 2/α.
    α = 2.0
    squeeze(x, t) = SVector(0.0, -α * x[2])
    problem = _slab(_inert(); nx = 2, transform = identity)
    problem = PyrolysisProblem(
        mesh = problem.mesh,
        material = problem.material,
        bc_set = BoundaryConditionSet(thermal = (top = AdiabaticBC(),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    sol = @test_logs (:warn, r"cell [12] is .* m across") match_mode = :any solve(
        problem;
        use_ale = true,
        correction = PrescribedCorrection(squeeze),
        min_thickness = 0.5e-3,
    )
    @test sol.retcode === :Terminated
    @test sol.outcome === :min_thickness
    @test sol.t[end] ≈ log(2) / α rtol = 1e-4
    # A cell at min_thickness at the start is refused; one just above it starts
    # and stops at once.
    mesh = problem.mesh
    x = reduce(vcat, mesh.positions)
    e = minimum(
        minimum(cell_extents(cell_corners(x, mesh.topology, i))) for
        i = 1:n_cells(mesh.topology)
    )
    @test e ≈ 1e-3 rtol = 1e-12
    cp = setup(problem; use_ale = true, correction = PrescribedCorrection(squeeze))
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
        (1, (; slip = (:left => 1, :right => 1))),
        (2, (; slip = (:left => 1, :right => 1))),
        (1, (; closure = :balance)),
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
