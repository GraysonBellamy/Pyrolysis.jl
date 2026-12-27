using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.States: state_length
using Pyrolysis.Assembly: residual!
using Pyrolysis.Integration: setup, integrate, consistent_state!
using Pyrolysis.Integration: kencarp4_policy, default_policy
using Pyrolysis.Kernels: ThermalBoundaryKernel, find_kernel
using Pyrolysis.Assembly: ResidualWorkspace

include(joinpath(@__DIR__, "..", "helpers", "lateral_law.jl"))

# A char-forming solid whose gas does not move, at reaction order `n`; the
# wood and the char conduct by `k` [W/(m·K)].
function _wood(; n = 1.0, k = (0.15, 0.08))
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = k[1],
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 0.0,
        ρ = 150.0,
        c = 1100.0,
        k = k[2],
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
        n,
    )
    return Material(name = :wood, components = (virgin, char, gas), reactions = (rxn,))
end

# `_wood` whose wood and char conduct four times as well along the first
# material axis as along the other two, which share one law; the gas conducts
# alike along every axis.
_grained_wood() = _wood(k = (PerAxis(0.6, 0.15, 0.15), PerAxis(0.32, 0.08, 0.08)))

_top() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)
const _Ξ = (z -> 450.0, z -> 15.0, z -> 0.5)
const _SLIP = (:left => 1, :right => 1)

# A 1 cm line of `n` cells heated on top.
_line(; n, material = _wood(), tend = 60.0) = PyrolysisProblem(
    mesh = uniform_mesh(0.01, n),
    material = material,
    bc_set = BoundaryConditionSet(thermal = (top = _top(), bottom = AdiabaticBC())),
    T_initial = z -> 300.0,
    ξ_initial = collect(_Ξ),
    tspan = (0.0, tend),
)

# The same line as `M` columns 1 m wide, the sides adiabatic.
_box(; n, M, material = _wood(), tend = 60.0) = PyrolysisProblem(
    mesh = box_mesh(
        collect(range(0.0, M; length = M + 1)),
        collect(range(0.0, 0.01; length = n + 1)),
    ),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _top(),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> f(x[2]) for f in _Ξ],
    tspan = (0.0, tend),
)

_cell(c, l, M) = c + (l - 1) * M
_node(a, b, M) = a + (b - 1) * (M + 1)

# Physical and trial states of the line: its start, a mixed reacting profile,
# a hot state, and the mixed profile with every differential unknown perturbed
# (the nodes by a twentieth of a cell, so they stay ordered).
function _states(cp)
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
    mixed() = cell(
        i -> 450.0 + 300.0 * i / n,
        i -> (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n, 0.3),
    )
    perturbed = mixed()
    for k in eachindex(perturbed)
        is_differential(L)[k] && (perturbed[k] *= 1 + 0.2 * sin(k))
    end
    if is_moving(L)
        h = minimum(s.reference.thickness)
        for nd = 1:n_nodes(L)
            r = position_index(L, nd)
            perturbed[r] = cp.u0[r] + 0.05h * sin(nd)
        end
    end
    return (;
        start = copy(cp.u0),
        mixed = mixed(),
        hot = cell(i -> 950.0, i -> (300.0, 40.0, 1.0)),
        perturbed,
    )
end

# A state of the line as a state of the box: every column a copy, each level's
# nodes at the line's node.
function _lift(u1, cp1, cp2, M)
    L1, L2 = cp1.def.layout, cp2.def.layout
    u2 = copy(cp2.u0)
    N = n_cells(L1)
    for l = 1:N, c = 1:M
        i = _cell(c, l, M)
        for j = 1:n_components(L1)
            u2[mass_index(L2, i, j)] = u1[mass_index(L1, l, j)]
        end
        u2[energy_index(L2, i)] = u1[energy_index(L1, l)]
    end
    if is_moving(L2)
        for b = 1:(N+1), a = 1:(M+1)
            u2[position_index(L2, _node(a, b, M), 2)] = u1[position_index(L1, b)]
        end
    end
    return u2
end

# The box's rows against the line's at each state, every row kind within
# 1e-12 of its largest entry: the masses and energies of every cell, and on a
# moving mesh the vertical position rows of every node (the node velocities of
# the consistent closure unknowns).
function _same_rows(cp1, cp2, M)
    L1, L2 = cp1.def.layout, cp2.def.layout
    N = n_cells(L1)
    for (name, state) in pairs(_states(cp1))
        @testset "$name" begin
            u1 = copy(state)
            is_moving(L1) && consistent_state!(u1, cp1.def, cp1.ws, 0.5)
            u2 = _lift(u1, cp1, cp2, M)
            is_moving(L2) && consistent_state!(u2, cp2.def, cp2.ws, 0.5)
            d1 = zeros(state_length(L1))
            d2 = zeros(state_length(L2))
            residual!(d1, u1, cp1.def, 0.5, cp1.ws)
            residual!(d2, u2, cp2.def, 0.5, cp2.ws)
            @test all(isfinite, d2)
            rows = Dict{Symbol,Vector{Tuple{Float64,Float64}}}()
            put!(kind, a, b) = push!(get!(rows, kind, Tuple{Float64,Float64}[]), (a, b))
            for l = 1:N, c = 1:M
                i = _cell(c, l, M)
                for j = 1:n_components(L1)
                    put!(:mass, d1[mass_index(L1, l, j)], d2[mass_index(L2, i, j)])
                end
                put!(:energy, d1[energy_index(L1, l)], d2[energy_index(L2, i)])
            end
            if is_moving(L2)
                for b = 1:(N+1), a = 1:(M+1)
                    put!(
                        :position,
                        d1[position_index(L1, b)],
                        d2[position_index(L2, _node(a, b, M), 2)],
                    )
                end
            end
            for (kind, p) in rows
                scale = maximum(abs(a) for (a, _) in p)
                @test maximum(abs(a - b) for (a, b) in p) <= 1e-12 * scale
            end
        end
    end
end

# A frame turned by θ about the direction a planar section does not resolve.
_turned(θ) = @SMatrix [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]

# The cell temperatures of every kept state.
_kept_T(sol) = [snapshot(sol, k).T for k in eachindex(snapshot_times(sol))]

# A 2 cm × 1 cm slab, distorted smoothly inside a fixed outline, heated on top.
_inside(x::SVector{2}) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)
_example(; material = _wood(), orientation = nothing, mesh_options...) = PyrolysisProblem(;
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 4);
        transform = _inside,
        mesh_options...,
    ),
    material,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
    orientation,
)

# The 2D example of a wood and char that conduct four times as well along an
# axis turned by 0.4 rad in the section as across it: `solve` returns what
# `setup` and `integrate` return, and the axes change the solution.
function _oriented_example_through_solve(energy)
    problem = _example(material = _grained_wood(), orientation = _turned(0.4))
    sol = solve(problem; energy_state = energy, dt = 1e-3)
    @test sol.retcode === :Success
    @test sol.t[end] == problem.tspan[2]
    @test all(k -> all(isfinite, snapshot(sol, k).T), eachindex(snapshot_times(sol)))
    cp = setup(problem; energy_state = energy, time_scale = 1e-3)
    @test _kept_T(integrate(cp; dt = 1e-3)) == _kept_T(sol)
    @test _kept_T(solve(_example(); energy_state = energy, dt = 1e-3)) != _kept_T(sol)
end

@testset "the 2D example through solve, fixed, the material's axes turned: $(energy) form" for energy in
                                                                                               (
    :temperature,
    :enthalpy,
)
    _oriented_example_through_solve(energy)
end

@testset "a line refuses slip by name and takes only its balance rows" begin
    line = _line(n = 4, tend = 1.0)
    @test_throws "`slip` applies to meshes of two or three dimensions" solve(
        line;
        use_ale = true,
        slip = (:top => 1,),
    )
    @test_throws "a line's mesh moves by its balance rows" solve(
        line;
        use_ale = true,
        closure = :potential,
    )
    a = solve(line; use_ale = true)
    b = solve(line; use_ale = true, closure = :balance)
    @test a.T == b.T
    @test a.z == b.z
end

@testset "a second-order reaction on N×M against the line: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    material = _wood(n = 2.0)
    @testset "fixed, M = $M" for M in (1, 2)
        cp1 = setup(_line(n = 8; material); energy_state = energy)
        cp2 = setup(_box(n = 8, M = M; material); energy_state = energy)
        _same_rows(cp1, cp2, M)
    end
    @testset "moving, M = $M, slip walls" for M in (1, 2)
        cp1 = setup(_line(n = 8; material); energy_state = energy, use_ale = true)
        cp2 = setup(
            _box(n = 8, M = M; material);
            energy_state = energy,
            use_ale = true,
            closure = :potential,
            slip = _SLIP,
        )
        _same_rows(cp1, cp2, M)
    end
    @testset "moving, one column, column closure" begin
        cp1 = setup(_line(n = 8; material); energy_state = energy, use_ale = true)
        cp2 = setup(
            _box(n = 8, M = 1; material);
            energy_state = energy,
            use_ale = true,
            closure = :column,
        )
        _same_rows(cp1, cp2, 1)
    end
    # After integration on a fixed mesh, from a first step long enough that its
    # error estimate is not round-off: the line's steps and temperatures.
    saveat = collect(0.0:10.0:60.0)
    s1 = solve(_line(n = 20; material); energy_state = energy, saveat, dt = 0.1)
    @test s1.retcode === :Success
    # The line under its default KLU, the box under its default UMFPACK.
    @test s1.raw_solution.alg.linsolve isa StructuredKLU
    @testset "integrated, fixed, M = $M" for M in (1, 2)
        s2 = solve(_box(n = 20, M = M; material); energy_state = energy, saveat, dt = 0.1)
        @test s2.retcode === :Success
        @test s2.raw_solution.alg.linsolve isa StructuredUMFPACK
        @test s2.t == s1.t
        @test s2.statistics.accepted == s1.statistics.accepted
        @test s2.statistics.rejected == s1.statistics.rejected
        @test snapshot_times(s2) == s1.t
        @test maximum(
            abs(snapshot(s2, k).T[_cell(c, l, M)] - s1.T[l, k]) for
            l = 1:20, c = 1:M, k in eachindex(s1.t)
        ) <= 1e-8
    end
end

# ============================================================================
# The solution on a mesh of two or three dimensions
# ============================================================================

_inert() = Material(
    name = :inert,
    components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
    reactions = (),
)

# An inert slab of 4 × 3 cells (or a box of 2 × 2 × 3 hexahedra) heated on
# top, sides adiabatic.
_inert_box(; three = false, tend = 20.0) = PyrolysisProblem(
    mesh = three ?
           box_mesh(
        range(0.0, 0.02; length = 3),
        range(0.0, 0.02; length = 3),
        range(0.0, 0.01; length = 4),
    ) : box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4)),
    material = _inert(),
    bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
    T_initial = x -> 300.0 + 1e3 * x[end],
    ξ_initial = [x -> 800.0],
    tspan = (0.0, tend),
    output_times = collect(0.0:(tend/4):tend),
)

@testset "solve returns on the 2D example: $(name), $(energy) form" for (name, build, kw) in
                                                                        (
        ("fixed", _example, (;)),
        (
            "moving between slip walls",
            _example,
            (; use_ale = true, closure = :potential, slip = _SLIP),
        ),
        (
            "one column, column closure",
            () -> _box(n = 8, M = 1; tend = 1.0),
            (; use_ale = true, closure = :column),
        ),
        (
            "a prescribed mesh velocity",
            _inert_box,
            (;
                use_ale = true,
                correction = PrescribedCorrection(
                    (x, t) -> 1e-4 * SVector(-(x[2] - 0.005), x[1] - 0.01),
                ),
            ),
        ),
        ("a fixed box of hexahedra", () -> _inert_box(three = true), (;)),
    ),
    energy in (:temperature, :enthalpy)

    problem = build()
    sol = solve(problem; energy_state = energy, kw...)
    @test sol.retcode === :Success
    @test sol.t == problem.output_times
    @test snapshot_times(sol) == sol.t
    @test sol.raw_solution.t == [problem.tspan[2]]
    # No field of a line's shape.
    @test isempty(sol.T) && isempty(sol.ξ) && isempty(sol.m)
    @test isempty(sol.z) && isempty(sol.correction_velocity) && isempty(sol.cell_centers)
    @test isempty(sol.gas.porosity)
    n = n_cells(problem.mesh.topology)
    for k in eachindex(sol.t)
        s = snapshot(sol, k)
        @test s.t == sol.t[k]
        @test length(s.T) == n && all(isfinite, s.T) && all(s.active)
        @test size(s.m, 2) == n && length(s.cell_centers) == n
        @test length(s.x) == n_nodes(problem.mesh.topology)
    end
    @test all(isfinite, sol.surface_T)
    @test occursin("Live cells: $n of $n", sprint(show, MIME("text/plain"), sol))
    @test_throws ArgumentError get_profile(sol, :T, 1)
    @test_throws ArgumentError sol(0.5)
end

# Every series and state the output observer records, against those of the
# driver that saves the states and reconstructs the series afterwards (a
# line's): the states bit for bit; the series bit for bit in the temperature
# form, and in the inventory form to the last bits the caloric inversion's
# warm start sets, on the scale of the series or, for the heat fluxes, of the
# deck's largest: an adiabatic face of a skewed cell conducts a round-off
# zero, which has no scale of its own.
function _same_outputs(a, b, energy)
    @test a.t == b.t
    @test a.statistics.accepted == b.statistics.accepted
    @test a.statistics.rejected == b.statistics.rejected
    for k in eachindex(a.t)
        u = Pyrolysis.Outputs._snapshot_state(a.snapshots, k)
        @test reinterpret(UInt64, u) == reinterpret(UInt64, b.raw_solution.u[k])
    end
    agree(x, y, scale = maximum(abs, y)) =
        energy === :temperature ? isequal(x, y) :
        all(i -> isequal(x[i], y[i]) || abs(x[i] - y[i]) <= 1e-12 * scale, eachindex(y))
    flux = maximum(
        maximum(abs, v) for tag in keys(b.boundary_heat_flux) for
        v in b.boundary_heat_flux[tag]
    )
    for f in (:surface_T, :mass_loss_rate)
        @test agree(getfield(a, f), getfield(b, f))
    end
    for f in (:boundary_T, :boundary_mass_flux, :boundary_area, :boundary_outflow),
        tag in keys(a.boundary_T)

        @test agree(getfield(a, f)[tag], getfield(b, f)[tag])
    end
    for tag in keys(a.boundary_T),
        (x, y) in zip(a.boundary_heat_flux[tag], b.boundary_heat_flux[tag])

        @test agree(x, y, flux)
    end
    for key in keys(a.extras)
        key === :deactivation_times && continue
        @test agree(a.extras[key], b.extras[key])
    end
    # The columns are read from the states' node positions alone.
    @test isequal(a.columns, b.columns)
end

# A 2 cm × 1 cm slab of 4 × 8 cells whose columns stand on the bottom, heated on the left
# half of its top, so that its columns shrink apart.
_half_heated_slab() = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 9)),
    material = _wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(AtFace((x, t) -> x[1] < 0.01 ? 5e4 : 0.0)) +
                  RadiativeBC(T_inf = 300.0),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
)

@testset "the observer against the saving driver: $(name), $(policy_name), $(energy) form" for (
        name,
        build,
        lines,
        kw,
    ) in (
        ("fixed", _example, 0, (;)),
        ("moving", _example, 0, (; use_ale = true, closure = :potential, slip = _SLIP)),
        (
            "moving along its columns",
            _half_heated_slab,
            5,
            (; use_ale = true, closure = :column),
        ),
    ),
    (policy_name, policy) in
    (("Rodas5P", default_policy()), ("KenCarp4", kencarp4_policy())),
    energy in (:temperature, :enthalpy)

    problem = build()
    cp = setup(problem; energy_state = energy, time_scale = 1e-3, kw...)
    for saveat in (problem.output_times, 0.25, [0.3, 0.6, 1.0], Float64[])
        a = Pyrolysis.Integration._integrate(
            cp,
            Val(true);
            dt = 1e-3,
            saveat,
            integrator_policy = policy,
        )
        b = Pyrolysis.Integration._integrate(
            cp,
            Val(false);
            dt = 1e-3,
            saveat,
            integrator_policy = policy,
        )
        @test a.retcode === b.retcode === :Success
        @test a.raw_solution.alg.linsolve isa
              (name == "fixed" ? StructuredUMFPACK : SplitUMFPACK)
        @test b.raw_solution.alg.linsolve isa
              (name == "fixed" ? StructuredUMFPACK : SplitUMFPACK)
        _same_outputs(a, b, energy)
        # One thickness a line of nodes along the columns, where they are declared.
        @test size(a.columns.thickness) == (lines, length(a.t))
        @test all(isfinite, a.columns.thickness)
        @test allunique(a.t)
        # A spacing and an empty vector record the start, a vector only what
        # it lists; the end always.
        @test (first(a.t) == 0.0) == (saveat isa Number || isempty(saveat) || 0.0 in saveat)
        @test last(a.t) == 1.0
    end
end

# Fixed steps of 1/128 s end exactly on every output time.
@testset "steps that end on the output times: the observer against the saving driver: $(name), $(policy_name), $(energy) form" for (
        name,
        kw,
    ) in (
        ("fixed", (;)),
        ("moving", (; use_ale = true, closure = :potential, slip = _SLIP)),
    ),
    (policy_name, policy) in
    (("Rodas5P", default_policy()), ("KenCarp4", kencarp4_policy())),
    energy in (:temperature, :enthalpy)

    cp = setup(_example(); energy_state = energy, time_scale = 1e-3, kw...)
    for saveat in (0.25, [0.5, 1.0])
        options = (; dt = 1 / 128, adaptive = false, saveat, integrator_policy = policy)
        a = Pyrolysis.Integration._integrate(cp, Val(true); options...)
        b = Pyrolysis.Integration._integrate(cp, Val(false); options...)
        @test a.retcode === b.retcode === :Success
        @test a.statistics.accepted == 128
        _same_outputs(a, b, energy)
        @test a.t == (saveat isa Number ? collect(0.0:0.25:1.0) : saveat)
    end
end

@testset "the steps are those of a solve without outputs" begin
    cp = setup(
        _example();
        use_ale = true,
        closure = :potential,
        slip = _SLIP,
        time_scale = 1e-3,
    )
    plain = integrate(cp; dt = 1e-3)
    for kw in
        ((; saveat = [1.0]), (; snapshots = [0.5]), (; saveat = Float64[], snapshots = 0.1))
        s = integrate(cp; dt = 1e-3, kw...)
        @test s.statistics.accepted == plain.statistics.accepted
        @test s.statistics.rejected == plain.statistics.rejected
        @test s.raw_solution.u[end] == plain.raw_solution.u[end]
    end
end

@testset "an output evaluation writes nothing the integrator's evaluations read" begin
    cp = setup(_example(); use_ale = true, closure = :potential, slip = _SLIP)
    own = Pyrolysis.Outputs._observer_definition(cp.def)
    k = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    k_own = find_kernel(ThermalBoundaryKernel, own.kernels)
    @test all(f -> k_own.states[f] !== k.states[f], eachindex(k.states))
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    fields(s) = [getfield(s, n) for n in fieldnames(typeof(s))]
    before = [fields(s) for s in k.states]
    u = cp.u0 .* (1 .+ 1e-3 .* sin.(1:length(cp.u0)))
    residual!(du, u, own, 0.5, ResidualWorkspace(own, cp.T0))
    @test all(isequal(before[f], fields(k.states[f])) for f in eachindex(k.states))
    # The kernel of its own was written.
    @test any(!isequal(before[f], fields(k_own.states[f])) for f in eachindex(k.states))
end

@testset "outputs before, at and after a stop; no time recorded twice" begin
    # The box is compressed at the rate α: its columns, 10 mm tall, reach half
    # their height at ln 2/α ≈ 0.35 s, where the solve stops.
    α = 2.0
    squeeze(x, t) = SVector(0.0, -α * x[2])
    problem = PyrolysisProblem(
        mesh = box_mesh([0.0, 0.01, 0.02], [0.0, 1e-3, 3e-3, 6e-3, 0.01]),
        material = _inert(),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(problem; use_ale = true, correction = PrescribedCorrection(squeeze))
    t_stop = log(2) / α
    for saveat in ([0.1, 0.2, 0.3, 0.5, 0.8], [0.1, 0.3], 0.05, Float64[])
        a =
            @test_logs (:warn, r"m long") match_mode = :any Pyrolysis.Integration._integrate(
                cp,
                Val(true);
                saveat,
                min_thickness = 5e-3,
            )
        b =
            @test_logs (:warn, r"m long") match_mode = :any Pyrolysis.Integration._integrate(
                cp,
                Val(false);
                saveat,
                min_thickness = 5e-3,
            )
        @test a.outcome === b.outcome === :min_thickness
        @test last(a.t) ≈ t_stop rtol = 1e-4
        @test allunique(a.t)
        @test all(<=(last(a.t)), a.t)
        _same_outputs(a, b, :temperature)
    end
end

@testset "a solve that fails before its first step: the start, once" begin
    # The centre node of a 2 × 2 box, moved at 1 m/s toward the far corner,
    # folds the upper right cell well before t = 0.9 s: no step of at least
    # `dtmin` is admissible.
    centre(x, t) = 16x[1] * (1 - x[1]) * x[2] * (1 - x[2]) * SVector(1.0, 1.0)
    problem = PyrolysisProblem(
        mesh = box_mesh([0.0, 0.5, 1.0], [0.0, 0.5, 1.0]),
        material = _inert(),
        bc_set = BoundaryConditionSet(thermal = (top = AdiabaticBC(),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(problem; use_ale = true, correction = PrescribedCorrection(centre))
    integrated(observed) =
        Pyrolysis.Integration._integrate(cp, Val(observed); dt = 1.0, dtmin = 0.9)
    a = integrated(true)
    b = integrated(false)
    @test a.statistics.accepted == 0
    @test a.retcode !== :Success
    @test a.t == [0.0]
    @test snapshot_times(a) == [0.0]
    @test snapshot(a, 1).T == fill(500.0, 4)
    _same_outputs(a, b, :temperature)
end

# ============================================================================
# The cross-section measure: what is extensive scales with the depth
# ============================================================================

# The example's section on an undistorted box, whose columns run along an axis, of a
# wood whose cross section follows its conversion.
_example_under_law(; mesh_options...) = lateral_section(
    box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4); mesh_options...),
)

const _DEPTH_CASES = (
    ("fixed", _example, (;)),
    (
        "moving between slip walls",
        _example,
        (; use_ale = true, closure = :potential, slip = _SLIP),
    ),
    ("moving under a lateral shrinkage law", _example_under_law, (; use_ale = true)),
)

# The factor of each row of the state (`state`) or of the residual (`residual`)
# between depths: masses, the inventory form's energy, the multipliers' rows and,
# under a lateral shrinkage law, the history pair and the area carry the depth;
# temperatures, positions, the multipliers and the lateral rate do not.
function _depth_factors(cp, Θ, what)
    L = cp.def.layout
    f = ones(state_length(L))
    inventory = energy_state(L) isa EnthalpyState
    for i = 1:n_cells(L)
        for j = 1:n_components(L)
            f[mass_index(L, i, j)] = Θ
        end
        inventory && (f[energy_index(L, i)] = Θ)
        if is_moving(L) && closure_unknowns(L) === :multipliers && what === :residual
            f[multiplier_index(L, i)] = Θ
        end
        if has_history(L)
            f[history_index(L, i, 1)] = f[history_index(L, i, 2)] = Θ
        end
    end
    has_chi(L) && (f[area_index(L)] = Θ)
    return f
end

# The row kinds of a state, for per-kind scales.
function _row_kind(L)
    kind = fill(:other, state_length(L))
    for i = 1:n_cells(L)
        for j = 1:n_components(L)
            kind[mass_index(L, i, j)] = Symbol(:mass, j)
        end
        kind[energy_index(L, i)] = :energy
        is_moving(L) &&
            closure_unknowns(L) === :multipliers &&
            (kind[multiplier_index(L, i)] = :multiplier)
        if has_history(L)
            kind[history_index(L, i, 1)] = :dry_gas
            kind[history_index(L, i, 2)] = :dry_solid
        end
    end
    if is_moving(L)
        for nd = 1:n_nodes(L), k = 1:dimension(L)
            kind[position_index(L, nd, k)] = Symbol(:position, k)
        end
    end
    if has_chi(L)
        kind[area_index(L)] = :area
        kind[lateral_rate_index(L)] = :lateral_rate
    end
    return kind
end

function _perturbed(cp)
    L = cp.def.layout
    u = copy(cp.u0)
    for r in eachindex(u)
        is_differential(L)[r] && (u[r] *= 1 + 0.2 * sin(r))
    end
    if is_moving(L)
        h = minimum(cp.def.setup.reference.thickness)
        for nd = 1:n_nodes(L), k = 1:2
            r = position_index(L, nd, k)
            u[r] += 0.05h * sin(r)
        end
    end
    if has_chi(L)
        # The dry gas of a conversion of a fifth, the area off the law's and off the
        # start's, a lateral rate.
        for i = 1:n_cells(L)
            u[history_index(L, i, 1)] = 0.2 * u[history_index(L, i, 2)]
        end
        u[area_index(L)] *= 0.87
        u[lateral_rate_index(L)] = -0.05
    end
    return u
end

@testset "rows at a depth are the depth-1 rows or the depth times them: $case, $(energy) form" for (
        case,
        build,
        kw,
    ) in _DEPTH_CASES,
    energy in (:temperature, :enthalpy)

    cp1 = setup(build(); energy_state = energy, kw...)
    L = cp1.def.layout
    kind = _row_kind(L)
    states = (("the start", copy(cp1.u0)), ("a perturbed state", _perturbed(cp1)))
    for Θ in (2.0, 0.5, 0.1)
        lift, scale = _depth_factors(cp1, Θ, :state), _depth_factors(cp1, Θ, :residual)
        rows = map(states) do (name, u1)
            # Fresh workspaces on both sides: the inventory form's caloric
            # inversion is warm-started from a workspace's last temperatures.
            a = setup(build(); energy_state = energy, kw...)
            b = setup(build(; cross_section = Θ); energy_state = energy, kw...)
            # The start lifts exactly, but for the consistent multipliers,
            # which are round-off on both sides.
            if Θ in (2.0, 0.5) && name == "the start"
                rows = findall(!=(:multiplier), kind)
                @test b.u0[rows] == (lift .* u1)[rows]
            end
            d1, dΘ = zeros(length(u1)), zeros(length(u1))
            residual!(d1, u1, a.def, 0.5, a.ws)
            residual!(dΘ, lift .* u1, b.def, 0.5, b.ws)
            (name, scale .* d1, dΘ)
        end
        # A kind's scale is its largest row over both states, so a kind that
        # is round-off at the consistent start is held to the perturbed one.
        kscale = Dict(
            k => maximum(abs(r[2][i]) for r in rows for i in findall(==(k), kind)) for
            k in unique(kind)
        )
        for (name, want, got) in rows
            @testset "depth $Θ, $name" begin
                if Θ in (2.0, 0.5)
                    @test got == want
                else
                    @test all(
                        i -> abs(got[i] - want[i]) <= 1e-12 * kscale[kind[i]],
                        eachindex(got),
                    )
                end
            end
        end
    end
end

# Every series and state of a solution a depth acts on, by name: `true` where
# the depth multiplies it.
function _depth_fields(sol)
    out = Tuple{String,Vector{Float64},Bool}[]
    add(name, v, extensive) =
        push!(out, (name, Float64.(collect(Iterators.flatten(v))), extensive))
    for k in eachindex(snapshot_times(sol))
        s = snapshot(sol, k)
        add("snapshot[$k].T", s.T, false)
        add("snapshot[$k].ξ", s.ξ, false)
        add("snapshot[$k].m", s.m, true)
        add("snapshot[$k].x", s.x, false)
        add("snapshot[$k].cell_centers", s.cell_centers, false)
        add("snapshot[$k].cross_section", s.cross_section, true)
    end
    add("surface_T", sol.surface_T, false)
    add("mass_loss_rate", sol.mass_loss_rate, false)
    for f in (:total_mass, :MLR_gauge, :surface_heat_flux_net, :surface_heat_flux_absorbed)
        add("extras.$f", getproperty(sol.extras, f), false)
    end
    for f in (:live_mass, :live_energy, :energy_rate, :cross_section_area_history)
        add("extras.$f", getproperty(sol.extras, f), true)
    end
    for tag in sort(collect(keys(sol.boundary_area)))
        add("boundary_area[$tag]", sol.boundary_area[tag], true)
        add("boundary_outflow[$tag]", sol.boundary_outflow[tag], true)
        add("boundary_T[$tag]", sol.boundary_T[tag], false)
        for f in keys(sol.boundary_heat_flux[tag])
            add("boundary_heat_flux[$tag].$f", sol.boundary_heat_flux[tag][f], false)
        end
    end
    return out
end

@testset "a solve at a depth scales what is extensive: $case, $(energy) form" for (
        case,
        build,
        kw,
    ) in _DEPTH_CASES,
    energy in (:temperature, :enthalpy)

    sol1 = solve(build(); energy_state = energy, dt = 0.1, kw...)
    @test sol1.retcode === :Success
    f1 = _depth_fields(sol1)
    # A heat flux that is round-off on both sides (the conduction series of
    # an adiabatic face) is held against the surface's absorbed flux.
    absorbed = maximum(abs, sol1.boundary_heat_flux[:top].absorbed)
    # The keyword omitted is depth 1, in every bit.
    one = solve(build(; cross_section = 1.0); energy_state = energy, dt = 0.1, kw...)
    @test all(((a, b),) -> isequal(a[2], b[2]), zip(f1, _depth_fields(one)))
    @test isequal(one.extras.gradient_support, sol1.extras.gradient_support)
    for Θ in (2.0, 0.5, 0.1)
        solΘ = solve(build(; cross_section = Θ); energy_state = energy, dt = 0.1, kw...)
        @test solΘ.retcode === :Success
        @test solΘ.statistics.accepted == sol1.statistics.accepted
        @test solΘ.statistics.rejected == sol1.statistics.rejected
        @test solΘ.t == sol1.t
        bound = Θ == 0.1 ? 1e-10 : 1e-11
        for ((name, v1, extensive), (_, vΘ, _)) in zip(f1, _depth_fields(solΘ))
            want = extensive ? Θ .* v1 : v1
            s = maximum(abs, filter(isfinite, want); init = 0.0)
            occursin(".conduction", name) && (s = max(s, absorbed))
            ok =
                length(vΘ) == length(want) && all(
                    i -> isequal(vΘ[i], want[i]) || abs(vΘ[i] - want[i]) <= bound * s,
                    eachindex(want),
                )
            ok || @info "depth $Θ: $name off" maximum(abs, vΘ .- want) s
            @test ok
        end
    end
end

# ============================================================================
# A symmetry tag through solve
# ============================================================================

# A 2 cm × 1 cm rectangle of 4 × 3 cells heated on top, convective on the
# right and adiabatic below, its :left a symmetry tag (with `symmetry = ()`
# unnamed, so adiabatic); the temperature varies along the plane.
_half_rectangle(;
    symmetry = (:left,),
    transform = identity,
    material = _wood(),
    orientation = nothing,
) = PyrolysisProblem(;
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4); transform),
    material,
    bc_set = BoundaryConditionSet(;
        thermal = (
            top = _top(),
            bottom = AdiabaticBC(),
            right = ConvectiveBC(h = 20.0, T_inf = 300.0),
        ),
        symmetry,
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 1e4 * x[1] * x[2] / 0.01,
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
    orientation,
)

# Every per-tag series of `sol` for `tag`, by name.
function _tag_series(sol, tag)
    out = Pair{String,Vector{Float64}}[
        "boundary_T[$tag]"=>sol.boundary_T[tag],
        "boundary_area[$tag]"=>sol.boundary_area[tag],
        "boundary_outflow[$tag]"=>sol.boundary_outflow[tag],
        "boundary_mass_flux[$tag]"=>sol.boundary_mass_flux[tag],
    ]
    for (k, v) in pairs(sol.boundary_heat_flux[tag])
        push!(out, "boundary_heat_flux[$tag].$k" => v)
    end
    for (k, v) in pairs(sol.boundary_position[tag])
        push!(out, "boundary_position[$tag].$k" => v)
    end
    return out
end

# On a rectangle under an isotropic conductivity every face is K-orthogonal,
# so the conduction takes its two-point form, which fits no gradient: the
# mirror datum leaves the solution as it is. Every series but the conduction
# series read on the adiabatic faces of :left and :bottom (which holds the
# corner cell's face) is held at 1e-12 of its largest magnitude; a conduction
# that fits gradients reads those two from the gradients of the cells on the
# plane.
function _symmetry_against_unnamed(energy)
    sym = solve(_half_rectangle(); energy_state = energy)
    plain = solve(_half_rectangle(symmetry = ()); energy_state = energy)
    @test sym.retcode === :Success
    @test plain.retcode === :Success
    @test sym.t == plain.t
    tags = sort(collect(keys(plain.boundary_T)))
    @test :left in tags
    @test sort(collect(keys(sym.boundary_T))) == tags
    off = String[]
    largest = 0.0
    for tag in tags
        for ((name, got), (_, want)) in zip(_tag_series(sym, tag), _tag_series(plain, tag))
            @test length(got) == length(want) == length(sym.t)
            @test all(isfinite, got)
            tag in (:left, :bottom) && endswith(name, ".conduction") && continue
            s = maximum(abs, want)
            gap = maximum(
                i -> got[i] == want[i] ? 0.0 : abs(got[i] - want[i]) / s,
                eachindex(want);
                init = 0.0,
            )
            gap <= 1e-12 || push!(off, name)
            largest = max(largest, gap)
        end
    end
    @info "a symmetry tag against the tag unnamed, $(energy) form: the largest relative difference of a series" largest
    @test isempty(off)
end

@testset "a symmetry tag through solve against the tag unnamed, fixed rectangle: $(energy) form" for energy in
                                                                                                     (
    :temperature,
    :enthalpy,
)
    _symmetry_against_unnamed(energy)
end

# The material's axes along x and z at the faces on the plane x = 0, and
# turned in the section by an angle that grows with x to 30° at the first
# column's width: the turn is exactly zero on the plane, whose normal is then
# a principal direction for the mirror datum.
_turning_from_plane(x) = _turned(π / 6 * min(1.0, x[1] / 0.005))

# A solve with the symmetry tag on the distorted half domain succeeds with
# finite series on the plane: on the fixed mesh the wood and char conduct
# four times as well along an axis turning away from the plane as across it;
# a moving mesh takes no orientation, so its material is isotropic.
function _symmetry_distorted(energy, oriented, options)
    problem =
        oriented ?
        _half_rectangle(
            transform = _inside,
            material = _grained_wood(),
            orientation = _turning_from_plane,
        ) : _half_rectangle(transform = _inside)
    sol = solve(problem; energy_state = energy, options...)
    @test sol.retcode === :Success
    for (name, v) in _tag_series(sol, :left)
        @test length(v) == length(sol.t)
        @test all(isfinite, v)
    end
end

@testset "a symmetry tag through solve on a distorted half domain, $(case): $(energy) form" for (
        case,
        oriented,
        options,
    ) in (
        ("fixed, the material's axes turning away from the plane", true, (;)),
        (
            "moving under the potential closure, isotropic",
            false,
            (; use_ale = true, closure = :potential, slip = (:right => 1,)),
        ),
    ),
    energy in (:temperature, :enthalpy)

    _symmetry_distorted(energy, oriented, options)
end

# ============================================================================
# The axis of a meridian section takes no declaration
# ============================================================================

using Pyrolysis.Kernels: ConductionKernel, TwoPoint

# The node map that moves each node along the second direction by
# `tand(shear)` times its first coordinate (`shear` in degrees): a side
# normal to the first direction, an axis among them, keeps its place and its
# normal, while every interior face turns off the line between its cells'
# centres, so a fixed mesh so moved is not K-orthogonal and its conduction
# keeps the form that fits gradients.
_sheared_rows(shear) = p -> SVector(p[1], p[2] + tand(shear) * p[1])

# A 1 cm square of 2 × 2 cells whose first side is the axis of a meridian
# section, or on a planar box a side tagged `:axis`, the box's rows sheared by
# `shear` degrees.
_axis_mesh(::Cylindrical) =
    box_mesh([0.0, 0.005, 0.01], [0.0, 0.005, 0.01]; coordinates = Cylindrical())
function _axis_mesh(::Planar; shear = 0.0)
    b = box_mesh([0.0, 0.005, 0.01], [0.0, 0.005, 0.01]; transform = _sheared_rows(shear))
    sides = ((:axis, :right), (:bottom, :top))
    return cell_mesh(
        b.positions,
        [c.nodes for c in b.topology.cells];
        tag = (i, k, s) -> sides[k][s+1],
    )
end

# `_wood` on that square (or on `mesh`), heated on top, under the further
# conditions `bc`.
_axis_problem(coordinates; mesh = _axis_mesh(coordinates), thermal = (;), bc...) =
    PyrolysisProblem(;
        mesh,
        material = _wood(),
        bc_set = BoundaryConditionSet(; thermal = merge((top = _top(),), thermal), bc...),
        T_initial = x -> 300.0,
        ξ_initial = [x -> f(x[2]) for f in _Ξ],
        tspan = (0.0, 1.0),
    )

# The message of the exception a `@test_throws` caught.
_message(caught) = sprint(showerror, caught.value)

function _axis_refusals()
    rz = Cylindrical()
    caught = @test_throws ArgumentError setup(
        _axis_problem(rz; thermal = (axis = AdiabaticBC(),)),
    )
    @test occursin("the axis :axis takes no boundary condition", _message(caught))
    @test occursin("its faces have no area", _message(caught))
    caught = @test_throws ArgumentError setup(
        _axis_problem(rz; mass = (axis = ImpermeableBC(),)),
    )
    @test occursin("the axis :axis takes no boundary condition", _message(caught))
    @test occursin("its faces have no area", _message(caught))
    caught = @test_throws ArgumentError setup(_axis_problem(rz; symmetry = (:axis,)))
    @test occursin("the axis :axis is a symmetry line of the mesh", _message(caught))
    @test occursin("it is not declared one", _message(caught))
    # A planar side tagged :axis takes them: a mass condition, and a symmetry
    # declaration. The box is K-orthogonal, so its conduction is two-point and
    # holds no mirror table; with the box's rows sheared the conduction fits
    # gradients, and the faces of the tag take the mirror datum.
    @test setup(_axis_problem(Planar(); mass = (axis = ImpermeableBC(),))) isa
          Pyrolysis.Integration.PreparedProblem
    cp = setup(_axis_problem(Planar(); symmetry = (:axis,)))
    @test find_kernel(ConductionKernel, cp.def.kernels) isa
          ConductionKernel{TwoPoint{Nothing},true,Nothing,Nothing}
    @test find_kernel(ThermalBoundaryKernel, cp.def.kernels).frames isa TwoPoint{Nothing}
    sheared = _axis_mesh(Planar(); shear = 0.5)
    cp = setup(_axis_problem(Planar(); mesh = sheared, symmetry = (:axis,)))
    topo = cp.def.setup.topology
    kernel = find_kernel(ConductionKernel, cp.def.kernels)
    @test !(kernel isa ConductionKernel{<:TwoPoint})
    @test findall(kernel.mirror) == sort(boundary_faces(topo, :axis))
end

@testset "a meridian section's axis takes no condition and no symmetry" begin
    _axis_refusals()
end

# ============================================================================
# The deformation gradient on a meridian section
# ============================================================================

using Pyrolysis.Closures: held_positions

# The deformation gradient of cell `i` in the state `u`.
_carried_gradient(L, u, i) =
    SMatrix{2,2}(ntuple(e -> u[deformation_index(L, i, mod1(e, 2), cld(e, 2))], Val(4)))

# Whether every cell's deformation gradient in the state `u` is the identity in every
# bit.
_carries_identity(L, u) =
    all(i -> isequal(_carried_gradient(L, u, i), one(SMatrix{2,2,Float64})), 1:n_cells(L))

# `setup` takes the rows on a meridian section and the closure no keyword names, the
# column closure: every node's radius is held, which the potential closure leaves free
# off the axis.
function _deformation_accepted(energy)
    prepared(; options...) = setup(
        _axis_problem(Cylindrical());
        energy_state = energy,
        use_ale = true,
        deformation = true,
        options...,
    )
    cp = prepared()
    L = cp.def.layout
    @test has_deformation(L)
    @test _carries_identity(L, cp.u0)
    held = held_positions(cp.def.closure)
    @test all(held[1:2:end])
    @test held == held_positions(prepared(; closure = :column).def.closure)
    @test held != held_positions(prepared(; closure = :potential).def.closure)
end

# A mesh moved at a prescribed velocity, zero along the radius on the axis, over a
# solid at rest: the radius of every cell's centre changes, and the gradient the state
# carries is the solid's. Its rows are differences of equal velocities, zero in every
# bit.
function _prescribed_over_a_solid_at_rest(energy)
    swirl(x, t) = 1e-4 * SVector(x[1] * (x[2] - 0.005) / 2e-4, x[1] - 0.01) * sin(2π * t)
    problem = PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 0.02; length = 5),
            range(0.0, 0.01; length = 5);
            coordinates = Cylindrical(),
        ),
        material = _inert(),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
        T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 2.0),
    )
    cp = setup(
        problem;
        energy_state = energy,
        use_ale = true,
        correction = PrescribedCorrection(swirl),
        deformation = true,
    )
    L = cp.def.layout
    saveat = collect(0.0:0.25:2.0)
    sol = integrate(cp; saveat)
    @test sol.retcode === :Success
    @test sol.t == snapshot_times(sol) == saveat
    centers = snapshot(sol, 1).cell_centers
    departure, hoop = 0.0, 0.0
    for k in eachindex(sol.t)
        u = Pyrolysis.Outputs._snapshot_state(sol.snapshots, k)
        @test _carries_identity(L, u)
        departure = maximum(
            i -> maximum(abs, _carried_gradient(L, u, i) - one(SMatrix{2,2,Float64})),
            1:n_cells(L);
            init = departure,
        )
        moved = snapshot(sol, k).cell_centers
        # The field's phase is a whole number of turns at t = 0, 1 and 2 s.
        isinteger(sol.t[k]) || @test all(i -> moved[i][1] != centers[i][1], 1:n_cells(L))
        hoop = maximum(i -> abs(moved[i][1] / centers[i][1] - 1), 1:n_cells(L); init = hoop)
    end
    @info "a prescribed mesh velocity over a solid at rest, $energy form" steps =
        sol.statistics.accepted departure_from_the_identity = departure hoop_stretch = hoop
end

@testset "a meridian section carries the deformation gradient on a moving mesh, and under a prescribed mesh velocity its rows keep the identity" begin
    @testset "$energy form" for energy in (:temperature, :enthalpy)
        _deformation_accepted(energy)
        _prescribed_over_a_solid_at_rest(energy)
    end
    # A line carries none.
    caught = @test_throws ArgumentError setup(
        _line(n = 4, tend = 1.0);
        use_ale = true,
        deformation = true,
    )
    @test occursin(
        "`deformation` applies to meshes of two or three dimensions",
        _message(caught),
    )
end

# ============================================================================
# A meridian section through solve
# ============================================================================

# A solid cylinder 1 cm in radius and 1 cm high of `_wood`, its meridian
# section of 3 × 4 cells from the axis, heated on top and on its side, its
# bottom adiabatic; hot enough that the solid reacts within the span.
_rz_cylinder() = PyrolysisProblem(
    mesh = box_mesh(
        collect(range(0.0, 0.01; length = 4)),
        collect(range(0.0, 0.01; length = 5));
        coordinates = Cylindrical(),
    ),
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), right = _top())),
    T_initial = x -> 600.0 + 2e4 * x[2] + 1e4 * x[1],
    ξ_initial = [x -> f(x[2]) for f in _Ξ],
    tspan = (0.0, 1.0),
    output_times = collect(0.0:0.25:1.0),
)

# Both energy forms on the fixed section: every per-tag series finite, the
# axis's included; the forms' temperatures the same to their tolerance; the
# solid converting while no mass crosses the boundary.
function _meridian_solve()
    reltol = 1e-6
    problem = _rz_cylinder()
    n = n_cells(problem.mesh.topology)
    temperature, enthalpy = map((:temperature, :enthalpy)) do energy
        solve(problem; energy_state = energy, reltol)
    end
    for sol in (temperature, enthalpy)
        @test sol.retcode === :Success
        @test sol.t == problem.output_times
        @test snapshot_times(sol) == sol.t
        tags = sort(collect(keys(sol.boundary_T)))
        @test tags == [:axis, :bottom, :right, :top]
        for tag in tags, (name, v) in _tag_series(sol, tag)
            @test length(v) == length(sol.t)
            @test all(isfinite, v)
        end
        # The solid converts; its gas stays in its cell and no face is open,
        # so the inventory of every component together holds.
        reactant = [sum(snapshot(sol, k).m[1, :]) for k in eachindex(sol.t)]
        @test all(<(0), diff(reactant))
        @test reactant[end] < 0.99 * reactant[1]
        live = sol.extras.live_mass
        @test maximum(abs, live .- live[1]) <= 1e-12 * live[1]
    end
    T(sol) = reduce(vcat, (snapshot(sol, k).T for k in eachindex(sol.t)))
    scale = maximum(abs, T(temperature))
    @test length(T(enthalpy)) == n * length(temperature.t)
    @test maximum(abs, T(temperature) .- T(enthalpy)) <= 1e2 * reltol * scale
end

@testset "a meridian section through solve, fixed, in both energy forms" begin
    _meridian_solve()
end

# ============================================================================
# An orientation through setup
# ============================================================================

using Pyrolysis.Kernels: ConvectedFrames, FaceFrames, with_frames

# `problem` with `orientation`, every other field as it is.
_oriented(problem, orientation) = PyrolysisProblem(;
    mesh = problem.mesh,
    material = problem.material,
    bc_set = problem.bc_set,
    T_initial = problem.T_initial,
    ξ_initial = problem.ξ_initial,
    tspan = problem.tspan,
    output_times = problem.output_times,
    orientation,
)

# A material without axes runs the kernels it runs without an orientation, so
# its rows are those of the problem without one at every state. The planar
# section's mesh is not built pinned: with use_ale = false `setup` pins it.
@testset "a scalar material with an orientation: the kernels and rows of the problem without one, $(name): $(energy) form" for (
        name,
        problem,
        orientation,
    ) in (
        (
            "a distorted planar section under a turning frame",
            _example(),
            x -> _turned(0.3 + 20.0 * x[1]),
        ),
        (
            "a meridian section from its axis, rings about the axis",
            _rz_cylinder(),
            rings_about((0.0, 0.0); grain = 2),
        ),
    ),
    energy in (:temperature, :enthalpy)

    plain = setup(problem; energy_state = energy)
    cp = setup(_oriented(problem, orientation); energy_state = energy)
    @test cp.def.setup.topology.pinned == plain.def.setup.topology.pinned
    @test typeof(cp.def.kernels) == typeof(plain.def.kernels)
    @test cp.u0 == plain.u0
    for (state, u) in pairs(_states(plain))
        @testset "$state" begin
            a = zeros(state_length(plain.def.layout))
            b = zeros(state_length(cp.def.layout))
            residual!(a, u, plain.def, 0.5, plain.ws)
            residual!(b, u, cp.def, 0.5, cp.ws)
            @test all(isfinite, a)
            @test b == a
        end
    end
end

# The 2D example of the wood and char that conduct four times as well along the
# grain as across it, the grain along x: on its box unbent, whose lines of nodes
# along z are its columns, or on its box as `_inside` bends it, which declares
# none; `inert`, its components without the reaction.
_along_the_grain(; bent = false, inert = false) = _example(
    material = inert ?
               Material(name = :inert, components = _grained_wood().components) :
               _grained_wood(),
    orientation = grain_along(1; radial = 2),
    transform = bent ? _inside : identity,
)

# A 2 cm × 2 cm × 1 cm box of 2 × 2 × 3 hexahedra of the same material and grain,
# heated on top.
_hexahedra_along_the_grain() = PyrolysisProblem(;
    mesh = box_mesh(
        range(0.0, 0.02; length = 3),
        range(0.0, 0.02; length = 3),
        range(0.0, 0.01; length = 4),
    ),
    material = _grained_wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(),)),
    T_initial = x -> 600.0 + 2e4 * x[3],
    ξ_initial = [x -> f(x[3]) for f in _Ξ],
    tspan = (0.0, 1.0),
    orientation = grain_along(1; radial = 2),
)

# `run()` throws an `ArgumentError` whose message holds `phrase`.
function _refused(run, phrase)
    caught = try
        run()
        nothing
    catch e
        e
    end
    @test caught isa ArgumentError
    @test occursin(phrase, caught === nothing ? "" : sprint(showerror, caught))
end

# The mesh the column closure moves holds the material's frames convected with
# it, one object in the state's setup and in the kernels that read a face's
# frame, and solves; the same box fixed holds a table of them, in the two-point
# form a box whose faces lie along the material's axes takes, and none in the
# state's setup.
function _orientation_on_a_moving_mesh(energy)
    problem = _along_the_grain()
    moving = setup(problem; energy_state = energy, use_ale = true)
    frames = find_kernel(ConductionKernel, moving.def.kernels).frames
    @test frames isa ConvectedFrames
    @test moving.def.setup.frames === frames
    @test find_kernel(ThermalBoundaryKernel, moving.def.kernels).frames === frames
    fixed = setup(problem; energy_state = energy)
    @test find_kernel(ConductionKernel, fixed.def.kernels).frames isa TwoPoint{<:FaceFrames}
    @test fixed.def.setup.frames === nothing
    sol = solve(problem; energy_state = energy, use_ale = true)
    @test sol.retcode === :Success
    @test sol.t[end] == problem.tspan[2]
    @test all(k -> all(isfinite, snapshot(sol, k).T), eachindex(snapshot_times(sol)))
end

# What a moving mesh with an orientation is refused for, by `setup` and by
# `solve`: the potential closure, named on a mesh that declares its columns or
# the default of one that declares none; a prescribed mesh velocity, over a
# material that does not react, as one moving through a solid at rest needs; three
# dimensions, under either closure.
function _orientation_refused(energy)
    column =
        "an orientation on a moving mesh is supported under the column closure " *
        "alone (closure = :column, on a mesh that declares its columns)"
    velocity =
        "an orientation needs a mesh that moves with the solid: a prescribed mesh " *
        "velocity moves the mesh through a solid at rest, whose frame the mesh's " *
        "motion does not turn"
    dimensions =
        "an orientation on a moving mesh needs two dimensions: the frame at a face " *
        "is convected along the face's edge"
    at_rest = PrescribedCorrection((x, t) -> zero(x))
    members = (
        (
            "the potential closure named",
            _along_the_grain(),
            (closure = :potential,),
            column,
        ),
        ("a mesh without columns", _along_the_grain(bent = true), (;), column),
        (
            "a prescribed mesh velocity",
            _along_the_grain(inert = true),
            (correction = at_rest,),
            velocity,
        ),
        ("hexahedra", _hexahedra_along_the_grain(), (;), dimensions),
        (
            "hexahedra, the column closure named",
            _hexahedra_along_the_grain(),
            (closure = :column,),
            dimensions,
        ),
    )
    @testset "$name" for (name, problem, options, phrase) in members
        for run in (setup, solve)
            _refused(phrase) do
                run(problem; energy_state = energy, use_ale = true, options...)
            end
        end
    end
end

@testset "an orientation is accepted on a mesh the column closure moves, and refused under the potential closure, under a prescribed mesh velocity and in three dimensions: $(energy) form" for energy in
                                                                                                                                                                                                (
    :temperature,
    :enthalpy,
)
    _orientation_on_a_moving_mesh(energy)
    _orientation_refused(energy)
end

# A conduction kernel takes one set of frames: a second set is refused on a
# kernel that holds one, and so is a set of the other kind than its mesh's.
function _one_set_of_frames()
    phrase =
        "the material's frames are attached to the conduction kernel of a mesh of more " *
        "than one dimension that holds no frames, contact table or mirror table yet"
    problem = _along_the_grain()
    bare(cp) = ConductionKernel(cp.def.setup.topology, cp.ws.derived.geometry)
    moving, fixed = setup(problem; use_ale = true), setup(problem)
    convected = moving.def.setup.frames
    table = find_kernel(ConductionKernel, fixed.def.kernels).frames.frames
    @test with_frames(bare(moving), convected).frames === convected
    @test with_frames(bare(fixed), table).frames === table
    @testset "$name" for (name, kernel, frames) in (
        (
            "a second set on a moving mesh's kernel",
            with_frames(bare(moving), convected),
            convected,
        ),
        ("a second set on a fixed mesh's kernel", with_frames(bare(fixed), table), table),
        ("convected frames on a fixed mesh's kernel", bare(fixed), convected),
        ("a table of frames on a moving mesh's kernel", bare(moving), table),
    )
        _refused(() -> with_frames(kernel, frames), phrase)
    end
end

@testset "a conduction kernel takes one set of frames, a table on a fixed mesh and convected frames on a moving one" begin
    _one_set_of_frames()
end

# A 2 cm × 1 cm rectangle of 2 × 2 cells of `_wood`, heated on top.
_quad(orientation) = PyrolysisProblem(;
    mesh = box_mesh([0.0, 0.01, 0.02], [0.0, 0.005, 0.01]),
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(),)),
    T_initial = x -> 300.0,
    ξ_initial = [x -> f(x[2]) for f in _Ξ],
    tspan = (0.0, 1.0),
    orientation,
)

@testset "setup evaluates the orientation at every face and refuses a frame of the wrong form, naming the face, its tag and the position" begin
    mesh = _quad(nothing).mesh
    topo = mesh.topology
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, mesh.positions), topo.cross_section, topo)
    centre(f) = g.face_center[f]
    first_face = "face 1, tagged :$(topo.faces[1].tag): "
    nan = @SMatrix [1.0 0.0 0.0; 0.0 NaN 0.0; 0.0 0.0 1.0]
    off = @SMatrix [1.0 1e-6 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    for (orientation, why) in (
        ([1.0 0.0; 0.0 1.0], "is not a 3 × 3 matrix of material axes"),
        (x -> [1.0, 0.0, 0.0], "is not a 3 × 3 matrix of material axes"),
        (nan, "holds a value that is not a finite real number"),
        (off, "are not orthonormal"),
    )
        caught = @test_throws ArgumentError setup(_quad(orientation))
        @test occursin(first_face, _message(caught))
        @test occursin("at $(centre(1))", _message(caught))
        @test occursin(why, _message(caught))
    end
    # A frame that is not finite at one face: the top face of the right column.
    corner = only(f for f in boundary_faces(topo, :top) if centre(f)[1] > 0.01)
    caught = @test_throws ArgumentError setup(
        _quad(x -> x[1] > 0.01 && x[2] > 0.0099 ? nan : _turned(0.2)),
    )
    @test occursin("face $corner, tagged :top: ", _message(caught))
    @test occursin("the orientation at $(centre(corner)) holds a value", _message(caught))
    # A point pith of the section at the centre of an interior face: the
    # vertical face between the two lower cells.
    pith = only(
        f for f in eachindex(topo.faces) if
        topo.faces[f].cells[2] != 0 && centre(f)[1] ≈ 0.01 && centre(f)[2] < 0.005
    )
    caught = @test_throws ArgumentError setup(_quad(rings_about(Tuple(centre(pith)))))
    @test occursin("face $pith, tagged :interior: ", _message(caught))
    @test occursin("undefined on the pith's line, at $(centre(pith))", _message(caught))
    # Off orthonormal by 1e-12, or a function of the position: set up.
    near = @SMatrix [1.0 1e-12 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    for orientation in (near, x -> _turned(x[1] / 0.02), rings_about((0.03, -0.01)))
        @test setup(_quad(orientation)) isa Pyrolysis.Integration.PreparedProblem
    end
end

# ============================================================================
# The mirror datum, the axis and the per-axis materials under the material's frame
# ============================================================================

# A wood charring to a char, no gas, each conducting per material axis by `kw`
# and `kc` [W/(m·K)]; `wood` the wood's further properties.
_axes_wood(kw, kc; wood...) = Material(
    name = :wood,
    components = (
        SolidComponent(:wood; ρ = 500.0, c = 1500.0, k = kw, ε = 0.9, wood...),
        SolidComponent(:char, ρ = 150.0, c = 1100.0, k = kc, ε = 0.95),
    ),
    reactions = (Reaction(:pyrolysis, 1 => 2; A = 1e10, E = 1.5e5, h = -3e5),),
)

# A law of its own on every axis, the wood's first a law of temperature (0.35
# at 600 K); `wood` the wood's further properties.
_distinct_axes(; wood...) =
    _axes_wood(PerAxis((0.20, 2.5e-4), 0.15, 0.13), PerAxis(0.10, 0.07, 0.07); wood...)

# One law on the two axes `pair` in every component, another on the third.
function _shared_axes(pair)
    w, c = fill(0.15, 3), fill(0.07, 3)
    other = only(setdiff(1:3, pair))
    w[other], c[other] = 0.40, 0.12
    return _axes_wood(PerAxis(w...), PerAxis(c...))
end

# `material` on `mesh` from 600 K under `orientation`, the tag `heated` heated,
# the tags `symmetry` mirror planes.
_axes_problem(mesh, material, orientation; heated = :top, symmetry = ()) =
    PyrolysisProblem(;
        mesh,
        material,
        bc_set = BoundaryConditionSet(;
            thermal = NamedTuple{(heated,)}((_top(),)),
            symmetry,
        ),
        T_initial = x -> 600.0,
        ξ_initial = [x -> 450.0, x -> 15.0],
        tspan = (0.0, 1.0),
        orientation,
    )

# A 1 cm square of 2 × 2 cells, planar, its rows sheared by `shear` degrees; a
# meridian section of 2 × 2 cells off the axis, from 2 mm.
_square(; shear = 0.0) =
    box_mesh([0.0, 0.005, 0.01], [0.0, 0.005, 0.01]; transform = _sheared_rows(shear))
_hollow() = box_mesh([0.002, 0.006, 0.01], [0.0, 0.005, 0.01]; coordinates = Cylindrical())

# A 60° sector of 2 × 2 cells between the radii 4 and 12 mm, its nodes moved
# by `_sheared_rows(shear)`, its sides tagged as the sector's.
function _sector(; shear = 0.0)
    mesh = sector_mesh([0.004, 0.008, 0.012], collect(range(0.0, π / 3; length = 3)))
    shear == 0 && return mesh
    sides = ((:inner, :outer), (:start, :stop))
    return cell_mesh(
        map(_sheared_rows(shear), mesh.positions),
        [c.nodes for c in mesh.topology.cells];
        tag = (i, k, s) -> sides[k][s+1],
    )
end

# The first axis along r, the second at 30° between z and the azimuth.
const _ACROSS_AXIS = @SMatrix [
    1.0 0.0 0.0
    0.0 cos(π / 6) -sin(π / 6)
    0.0 sin(π / 6) cos(π / 6)
]

# Whether the conduction kernel of `cp` forms each face's tensor from the
# material's frames in the form that fits gradients, and the faces it gives
# the mirror datum.
_frames_held(cp) =
    typeof(find_kernel(ConductionKernel, cp.def.kernels)).parameters[1] <: FaceFrames
_mirror_count(cp) = count(find_kernel(ConductionKernel, cp.def.kernels).mirror)

# The conduction of `cp` in its two-point form under the material's frames:
# the kernel holds the frames and no held-face or mirror table, and the
# thermal boundary conducts two-point under the same frames.
function _two_point_frames(cp)
    conduction = find_kernel(ConductionKernel, cp.def.kernels)
    @test conduction isa ConductionKernel{<:TwoPoint{<:FaceFrames},true,Nothing,Nothing}
    @test conduction.frames.frames.held === nothing
    @test find_kernel(ThermalBoundaryKernel, cp.def.kernels).frames === conduction.frames
end

# The refusal of a face `f` of `:tag` taking the mirror datum whose normal is
# not principal for the frame.
_not_principal(f, tag) =
    "the face $f of :$tag takes the mirror datum, but its normal is not a principal " *
    "direction of the material's frame there"

# The first face of `tag` on `mesh`.
_first_face(mesh, tag) = minimum(boundary_faces(mesh.topology, tag))

# A symmetry face, or the axis, oblique to an axis whose law differs from the
# other in-plane axis's is refused by the frame, naming the face and its tag;
# a material whose in-plane axes share one law takes the same frame. The
# square and the sector are K-orthogonal for such a material, whose in-plane
# tensor is a multiple of the identity, so they take the two-point form under
# the frames; with their rows sheared they fit gradients, and the symmetry
# faces take the mirror datum.
function _oblique_mirrors()
    turned = _turned(π / 6)
    mesh = _square()
    problem = _axes_problem(mesh, _distinct_axes(), turned; symmetry = (:left,))
    caught = @test_throws ArgumentError setup(problem)
    @test occursin(_not_principal(_first_face(mesh, :left), :left), _message(caught))
    cp = setup(_axes_problem(mesh, _shared_axes((1, 2)), turned; symmetry = (:left,)))
    _two_point_frames(cp)
    sheared = _square(shear = 0.5)
    cp = setup(_axes_problem(sheared, _shared_axes((1, 2)), turned; symmetry = (:left,)))
    @test _frames_held(cp)
    @test _mirror_count(cp) == length(boundary_faces(sheared.topology, :left))
    # A uniform frame on a sector: the normal of the :start ray is the third
    # axis, the :stop ray at 60° is oblique to the second and third.
    mesh = _sector()
    across = grain_along(3; radial = 1)
    caught = @test_throws ArgumentError setup(
        _axes_problem(
            mesh,
            _distinct_axes(),
            across;
            heated = :outer,
            symmetry = (:start, :stop),
        ),
    )
    @test occursin(_not_principal(_first_face(mesh, :stop), :stop), _message(caught))
    shared(sector) = _axes_problem(
        sector,
        _shared_axes((2, 3)),
        across;
        heated = :outer,
        symmetry = (:start, :stop),
    )
    _two_point_frames(setup(shared(mesh)))
    cp = setup(shared(_sector(shear = 0.5)))
    @test _frames_held(cp)
    @test _mirror_count(cp) == 4
    # The axis of a meridian section, its radial direction oblique to the frame;
    # with the mid-plane declared a symmetry face too, the axis faces, numbered
    # first, are refused.
    mesh = _axis_mesh(Cylindrical())
    axis = minimum(axis_faces(mesh.topology))
    for symmetry in ((), (:top,))
        caught = @test_throws ArgumentError setup(
            _axes_problem(mesh, _distinct_axes(), turned; heated = :bottom, symmetry),
        )
        @test occursin(_not_principal(axis, :axis), _message(caught))
    end
    # The mid-plane of a section off the axis.
    mesh = _hollow()
    caught = @test_throws ArgumentError setup(
        _axes_problem(mesh, _distinct_axes(), turned; heated = :bottom, symmetry = (:top,)),
    )
    @test occursin(_not_principal(_first_face(mesh, :top), :top), _message(caught))
end

@testset "a mirror face oblique to axes of different laws is refused by name; axes sharing one law are accepted" begin
    _oblique_mirrors()
end

# A solid of the conductivities `k` along its axes on a 1 m square of 5 × 5
# cells (a meridian section from the axis where `meridian`), its rows sheared
# by `shear` degrees, under `orientation`, the tags `symmetry` mirror planes.
function _solid_axes(k, orientation; meridian = false, symmetry = (), shear = 0.0)
    solid = SolidComponent(:s; ρ = 1000.0, c = 1000.0, k)
    return PyrolysisProblem(;
        mesh = box_mesh(
            0:0.2:1,
            0:0.2:1;
            coordinates = meridian ? Cylindrical() : Planar(),
            transform = _sheared_rows(shear),
        ),
        material = Material(name = :solid, components = (solid,), reactions = ()),
        bc_set = BoundaryConditionSet(; symmetry),
        T_initial = x -> 450.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
        orientation,
    )
end

# The cells of the column `x < 0.2` (`near = :left`) or `x > 0.8`
# (`near = :right`) hold a solid of conductivities `(1, 1e4, 1e4)` along its
# axes, every other cell an isotropic one, under `orientation`; the side
# `:right` is a mirror plane.
function _column_axes(near, orientation)
    iso = SolidComponent(:iso; ρ = 1000.0, c = 1000.0, k = 1.0)
    axes = SolidComponent(:axes; ρ = 1000.0, c = 1000.0, k = PerAxis(1.0, 1e4, 1e4))
    column = near === :right ? (x -> x[1] > 0.8) : (x -> x[1] < 0.2)
    return PyrolysisProblem(;
        mesh = box_mesh(0:0.2:1, 0:0.2:1),
        material = Material(name = :column, components = (iso, axes), reactions = ()),
        bc_set = BoundaryConditionSet(; symmetry = (:right,)),
        T_initial = x -> 450.0,
        ξ_initial = [x -> column(x) ? 0.0 : 1000.0, x -> column(x) ? 1000.0 : 0.0],
        tspan = (0.0, 1.0),
        orientation,
    )
end

# The tangential part of the flux, relative to the flux, through a face normal
# to the first axis of a frame tilted by `ε` in the plane, the conductivities
# `(1, ρ, ρ)` along the axes.
function _off_normal(ε, ρ)
    normal = cos(ε)^2 + ρ * sin(ε)^2
    tangential = (1 - ρ) * sin(ε) * cos(ε)
    return abs(tangential) / hypot(normal, tangential)
end

# The refusal of the tensor at the start at the face `f` of `:tag`, and the
# relative size it gives.
function _start_refusal(caught, f, tag)
    m = _message(caught)
    @test occursin(
        "the face $f of :$tag takes the mirror datum, but at the start the material's " *
        "conductivities turn the flux through it off its normal: the tangential part is ",
        m,
    )
    @test occursin("of the flux, above 1.0e-8", m)
    found = match(r"the tangential part is (\S+) of the flux", m)
    return found === nothing ? NaN : parse(Float64, found[1])
end

# A frame within the frame test's tolerance of a mirror face's normal is
# refused where the conductivities at the start, of the face's own cell, turn
# the flux off the normal by more than 1e-8 of it.
function _start_state_mirrors()
    ε = 5e-9
    left = _first_face(_solid_axes(1.0, nothing).mesh, :left)
    for ρ in (1e9, 1e4)
        caught = @test_throws ArgumentError setup(
            _solid_axes(PerAxis(1.0, ρ, ρ), _turned(ε); symmetry = (:left,)),
        )
        @test isapprox(_start_refusal(caught, left, :left), _off_normal(ε, ρ); rtol = 1e-12)
    end
    # A tilt of 1e-13 is accepted. It is below the tolerance of the two-point
    # form too (1e-10 in the sine of the angle between `K n` and the line
    # between the cell centres), so the box conducts two-point under the frames.
    cp = setup(_solid_axes(PerAxis(1.0, 1e4, 1e4), _turned(1e-13); symmetry = (:left,)))
    _two_point_frames(cp)
    # The same tilt into the azimuth of a meridian section from the axis: the
    # axis faces' normal stays principal for the tensor. The tilt leaves the
    # in-plane part of every axis along r or z, so the section conducts
    # two-point under the frames; with its rows sheared it fits gradients, and
    # the axis's five faces take the mirror datum.
    azimuth = @SMatrix [cos(ε) 0.0 -sin(ε); 0.0 1.0 0.0; sin(ε) 0.0 cos(ε)]
    cp = setup(_solid_axes(PerAxis(1.0, 1e9, 1e9), azimuth; meridian = true))
    _two_point_frames(cp)
    cp = setup(_solid_axes(PerAxis(1.0, 1e9, 1e9), azimuth; meridian = true, shear = 0.5))
    @test _frames_held(cp)
    @test _mirror_count(cp) == 5
    # The cell beside the mirror face is read: refused where the column of
    # ratio 1e4 is beside it, accepted where it is across the square. The tilt
    # of 5e-9 in the plane is above the tolerance of the two-point form, so the
    # square fits gradients under the frames.
    right = _first_face(_column_axes(:right, nothing).mesh, :right)
    caught = @test_throws ArgumentError setup(_column_axes(:right, _turned(ε)))
    @test isapprox(_start_refusal(caught, right, :right), _off_normal(ε, 1e4); rtol = 1e-12)
    cp = setup(_column_axes(:left, _turned(ε)))
    @test _frames_held(cp)
end

@testset "a mirror face is refused where the start's conductivities in its cell turn the flux off its normal" begin
    _start_state_mirrors()
end

# A meridian section holds a material whose azimuth is a principal direction
# of every group of axes sharing a law: the grain along the axis or along r
# sets up; the grain across the axis is refused by name unless the two axes
# that leave the azimuth share one law. Every frame it takes has each group's
# in-plane tensor along r and z, so the section conducts two-point under the
# frames.
function _meridian_axes()
    mesh = _axis_mesh(Cylindrical())
    for orientation in (grain_along(2; radial = 1), grain_along(1; radial = 2))
        cp = setup(_axes_problem(mesh, _distinct_axes(), orientation))
        _two_point_frames(cp)
    end
    caught = @test_throws ArgumentError setup(
        _axes_problem(mesh, _distinct_axes(), _ACROSS_AXIS),
    )
    @test occursin(
        "the material is not symmetric about the axis at the face 1 of " *
        ":$(mesh.topology.faces[1].tag): a meridian section holds a material whose " *
        "frame has the azimuth as a principal direction (a body with the grain across " *
        "its axis is a planar section)",
        _message(caught),
    )
    cp = setup(_axes_problem(mesh, _shared_axes((2, 3)), _ACROSS_AXIS))
    _two_point_frames(cp)
end

@testset "a meridian section refuses a grain across its axis by name and takes a grain along r or z" begin
    _meridian_axes()
end

using Pyrolysis.Kernels: GasTransportKernel

# `_distinct_axes`'s conductivities in a porous wood and char holding a gas;
# `wood` the wood's permeability and transfer coefficient.
_gas_axes(; wood...) = Material(
    name = :wood,
    components = (
        SolidComponent(
            :wood;
            ρ = 500.0,
            ρ_intrinsic = 1500.0,
            c = 1500.0,
            k = PerAxis((0.20, 2.5e-4), 0.15, 0.13),
            ε = 0.9,
            wood...,
        ),
        SolidComponent(
            :char,
            ρ = 150.0,
            ρ_intrinsic = 1800.0,
            c = 1100.0,
            k = PerAxis(0.10, 0.07, 0.07),
            ε = 0.95,
            λ = 1e-5,
            κ = 1e-12,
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

# `material` on the square from 600 K under `orientation`, the top heated and
# open to a reservoir of the gas at 1 atm through the film, the pores holding
# the gas at that pressure.
_gas_axes_problem(material, orientation) = PyrolysisProblem(;
    mesh = _square(),
    material,
    bc_set = BoundaryConditionSet(
        thermal = (top = _top(),),
        mass = (
            top = AmbientGasBC(
                GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (gas = 1.0,)),
            ),
        ),
    ),
    T_initial = x -> 600.0,
    ξ_initial = [
        x -> 450.0,
        x -> 15.0,
        x -> 101325.0 * 0.06 / (8.314462618 * 600.0) * (1 - 450 / 1500 - 15 / 1800),
    ],
    tspan = (0.0, 1.0),
    orientation,
)

# A per-axis conductivity on a mesh of two dimensions needs an orientation;
# with one, a permeability or a gas transfer coefficient per material axis
# sets up, validates and solves, the gas transport holding the material's
# frames with the wood's law along each axis, and one zero along every axis
# sets up with the conduction's frames. The grain lies along the square's
# sides, so the conduction is two-point under the frames.
function _per_axis_orientation()
    plain = _axes_problem(_square(), _distinct_axes(), nothing)
    for run in (setup, solve, validate_problem)
        caught = @test_throws ArgumentError run(plain)
        @test occursin(
            "component :wood of material wood has a property per material axis, and on a " *
            "mesh of more than one dimension the problem gives the material's " *
            "orientation: PyrolysisProblem(...; orientation = ...)",
            _message(caught),
        )
    end
    oriented = grain_along(1; radial = 2)
    for (field, per_axis, wood) in (
        (:permeability, :κ, (; κ = PerAxis(1e-13, 1e-16, 1e-16), λ = 1.5e-6)),
        (:gas_transfer_coeff, :λ, (; κ = 1e-14, λ = PerAxis(1.5e-5, 1.5e-6, 1.2e-6))),
    )
        problem = _gas_axes_problem(_gas_axes(; wood...), oriented)
        @test validate_problem(problem)
        cp = setup(problem)
        frames = find_kernel(GasTransportKernel, cp.def.kernels).frames
        @test frames isa FaceFrames
        for a = 1:3
            @test getfield(frames.axes[a].components[1], field) === wood[per_axis].axes[a]
        end
        _two_point_frames(cp)
        @test solve(problem).retcode === :Success
    end
    zero_κ =
        _axes_problem(_square(), _distinct_axes(; κ = PerAxis(0.0, 0.0, 0.0)), oriented)
    @test validate_problem(zero_κ)
    _two_point_frames(setup(zero_κ))
end

@testset "a per-axis material on a mesh of two dimensions is refused without an orientation and sets up with one, its gas transport per material axis included" begin
    _per_axis_orientation()
end
