using Test
using Pyrolysis
using Pyrolysis.Outputs
using Pyrolysis.Integration
using Pyrolysis.Integration: rodas5p_policy, fbdf_policy, kencarp4_policy, default_policy
using Pyrolysis.Integration: default_linear_solver
using Pyrolysis.Closures: EquidistributionCorrection, EQUIDISTRIBUTION_TIME
using OrdinaryDiffEq: DiscreteCallback, terminate!

# An ablating solid, as in the deactivation tests: it decomposes to a gas that
# takes no volume, so on a moving mesh a cell's thickness falls with its
# condensed mass and the cells at the heated top deactivate one by one.
function _ablator(n; L = 3e-3, t_end = 0.8, from_bottom = false, output_times = nothing)
    ρ, c, k = 1000.0, 1000.0, 1.0
    R, E, Tp, T0 = 8.314462618, 1.0e5, 700.0, 300.0
    v = 2.0e-3
    A = v^2 * E * (Tp - T0) * exp(E / (R * Tp)) / (k / (ρ * c) * R * Tp^2)
    solid = SolidComponent(:solid, ρ = ρ, φ = 0.3, c = c, k = k, λ = 1e-6)
    gas = GaseousComponent(:gas, M = 0.05, c = c, k = 0.02)
    mat = Material(
        name = :ablator,
        components = (solid, gas),
        reactions = (Reaction(:ablate, 1 => 2; A = A, E = E, h = 1.0e6),),
    )
    heated = HeatFluxBC(2.8e6)
    thermal =
        from_bottom ? (top = AdiabaticBC(), bottom = heated) :
        (top = heated, bottom = AdiabaticBC())
    return PyrolysisProblem(
        mesh = uniform_mesh(L, n),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = thermal,
            mass = (
                top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = from_bottom ? (z -> T0 + 1e5 * (L - z)) : (z -> T0 + 1e5 * z),
        ξ_initial = [z -> ρ, z -> 0.0],
        tspan = (0.0, t_end),
        output_times = something(output_times, collect(0.0:0.05:t_end)),
    )
end

const _TOL = (abstol = 1e-7, reltol = 1e-5)

# Wood holding water in equilibrium with its pore vapour, heated through its
# top face, which is open to a reservoir at the start's humidity: the water
# evaporates near the face, part of the vapour leaves and part condenses deeper.
function _wet_slab(n; t_end = 60.0)
    wood = SolidComponent(
        :wood;
        ρ = 400.0,
        ρ_intrinsic = 1500.0,
        c = 1500.0,
        k = 0.12,
        λ = 5e-7,
        κ = 1e-15,
    )
    water = LiquidComponent(:water; ρ = 1000.0, c = 4180.0, k = 0.6)
    vapour = GaseousComponent(:vapour; M = 0.018015, c = 1900.0, k = 0.025)
    air = GaseousComponent(:air; M = 0.02897, c = 1006.0, k = 0.026)
    material = Material(
        name = :wet_wood,
        components = (wood, water, vapour, air),
        phase_changes = (
            PhaseChange(
                :moisture,
                :water => :vapour;
                activity = CAST_SPRUCE,
                sorbents = (:wood,),
            ),
        ),
        mixing = MaterialMixing(
            k = MixingSpec(PARALLEL),
            λ = MixingSpec(PARALLEL),
            κ = MixingSpec(PARALLEL),
        ),
    )
    T0, T∞, P = 300.0, 450.0, 101325.0
    ξc = (400.0, 40.0, 0.0, 0.0)
    ξ_v = equilibrium_vapour_concentration(material, ξc, T0)
    p_v = equilibrium_vapour_pressure(material, ξc, T0)
    ξ_air = background_gas_concentration(material, :air, ξc, T0; P = P - p_v)
    reservoir =
        GasReservoir(P = P, T = T∞, mole_fractions = (vapour = p_v / P, air = 1 - p_v / P))
    return PyrolysisProblem(
        mesh = uniform_mesh(0.004, n),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = ConvectiveBC(h = 50.0, T_inf = T∞), bottom = AdiabaticBC()),
            mass = (top = AmbientGasBC(reservoir), bottom = ImpermeableBC()),
        ),
        T_initial = z -> T0,
        ξ_initial = [z -> ξc[1], z -> ξc[2], z -> ξ_v, z -> ξ_air],
        tspan = (0.0, t_end),
        output_times = collect(0.0:5.0:t_end),
    )
end

@testset "evaporation and condensation series: $form" for form in (:temperature, :enthalpy)
    dry = Integration.solve(_ablator(6; t_end = 0.1); energy_state = form, _TOL...)
    @test length(dry.extras.evaporation_rate) == length(dry.t)
    @test length(dry.extras.condensation_rate) == length(dry.t)
    @test all(iszero, dry.extras.evaporation_rate)
    @test all(iszero, dry.extras.condensation_rate)

    sol = Integration.solve(_wet_slab(12); energy_state = form, _TOL...)
    @test sol.retcode === :Success
    x = sol.extras
    v = findfirst(==(:vapour), sol.gas.species)
    area = sum(sol.m[:, :, 1]) / x.total_mass[1]
    @test all(>=(0), x.evaporation_rate) && all(>=(0), x.condensation_rate)
    # Water leaves near the heated face while vapour condenses deeper.
    @test count(
        k -> x.evaporation_rate[k] > 0 && x.condensation_rate[k] > 0,
        2:length(sol.t),
    ) >= length(sol.t) ÷ 2
    @test maximum(x.condensation_rate) > 1e-3 * maximum(x.evaporation_rate)
    # Their difference is the vapour's net production at every saved time.
    for k in eachindex(sol.t)
        net = (x.evaporation_rate[k] - x.condensation_rate[k]) * area
        gross = (x.evaporation_rate[k] + x.condensation_rate[k]) * area
        @test isapprox(net, sol.gas.production[v, k]; rtol = 0, atol = 1e-12 * gross)
    end
    # The vapour that leaves comes from the net evaporation.
    @test x.evaporation_rate[end] > x.condensation_rate[end]
end

@testset "accessors on a moving deactivating deck: $form" for form in
                                                              (:temperature, :enthalpy)
    problem = _ablator(12)
    sol = Integration.solve(
        problem;
        use_ale = true,
        deactivation = true,
        energy_state = form,
        _TOL...,
    )
    @test sol.retcode === :Success
    @test length(sol.events) >= 3
    nt = length(sol.t)
    mid = nt ÷ 2
    @test sol.t === sol.t
    @test sol.T === sol.T
    @test sol.ξ === sol.ξ
    @test sol.extras.gas_generation_rate === sol.extras.gas_generation_rate
    @test length(sol.t) == nt

    # Cell positions at a saved time, the initial ones at the first, NaN for
    # the deactivated cells, which are those beyond the outermost live node.
    z0 = [p[1] for p in problem.mesh.positions]
    @test sol.cell_centers[:, 1] == [(z0[i] + z0[i+1]) / 2 for i = 1:12]
    for k in (1, mid, nt)
        x = sol.cell_centers[:, k]
        live = sol.extras.live_cells[k]
        @test all(isfinite, x[1:live]) && all(isnan, x[(live+1):end])
        z = sol.z[:, k]
        @test x[1:live] == [(z[i] + z[i+1]) / 2 for i = 1:live]
    end
    @test isequal(sol.cell_centers[:, end], sol.cell_centers[:, nt])
    @test sol.extras.live_cells[end] < sol.extras.live_cells[1]

    # Profiles: every field at a saved time, deactivated cells NaN.
    live = sol.extras.live_cells[nt]
    @test isequal(get_profile(sol, :T, nt), sol.T[:, nt])
    @test isequal(get_profile(sol, :ξ, nt), sol.ξ[:, :, nt])
    @test isequal(get_profile(sol, :ξ2, nt), sol.ξ[2, :, nt])
    m = get_profile(sol, :m, nt)
    @test m[:, 1:live] == sol.m[:, 1:live, nt]
    @test all(isnan, m[:, (live+1):end])
    @test isequal(get_profile(sol, :m1, nt), m[1, :])
    z = get_profile(sol, :z, nt)
    @test z[1:(live+1)] == sol.z[1:(live+1), nt] && all(isnan, z[(live+2):end])
    @test_throws ArgumentError get_profile(sol, :P, nt)
    fixed = Integration.solve(_ablator(6; t_end = 0.1); energy_state = form, _TOL...)
    @test get_profile(fixed, :z, 1) == [p[1] for p in fixed.problem.mesh.positions]
    @test_throws BoundsError get_profile(fixed, :z, 0)
    @test_throws BoundsError get_profile(fixed, :z, length(fixed.t) + 1)

    fixed_burnout =
        Integration.solve(_ablator(12); deactivation = true, energy_state = form, _TOL...)
    live_fixed = fixed_burnout.extras.live_cells[end]
    @test 0 < live_fixed < 12
    fixed_z = get_profile(fixed_burnout, :z, lastindex(fixed_burnout.t))
    @test fixed_z[1:(live_fixed+1)] ==
          [p[1] for p in fixed_burnout.problem.mesh.positions[1:(live_fixed+1)]]
    @test all(isnan, fixed_z[(live_fixed+2):end])

    # The fields at a time: at a saved time the saved ones; between two saved
    # states no event separates, the reconstruction of the integrator's
    # interpolant, whose masses are the states; refused across an event.
    for k in (1, mid, nt)
        f = sol(sol.t[k])
        @test f.t == sol.t[k]
        @test isequal(f.T, sol.T[:, k])
        @test isequal(f.ξ, sol.ξ[:, :, k])
        @test f.m == sol.m[:, :, k]
        @test isequal(f.z, sol.z[:, k])
        @test isequal(f.cell_centers, sol.cell_centers[:, k])
    end
    separated(a, b) = any(e -> a < e.t <= b, sol.events)
    quiet = findfirst(
        k -> !separated(sol.t[k], sol.t[k+1]) && sol.extras.live_cells[k] < 12,
        1:(nt-1),
    )
    @test quiet !== nothing
    a, b = sol.t[quiet], sol.t[quiet+1]
    t = (2a + b) / 3
    f = sol(t)
    θ = (t - a) / (b - a)
    live = sol.extras.live_cells[quiet]
    @test f.m[:, 1:live] ≈
          (1 - θ) .* sol.m[:, 1:live, quiet] .+ θ .* sol.m[:, 1:live, quiet+1] rtol = 1e-12
    @test all(isnan, f.T[(live+1):end]) && all(isfinite, f.T[1:live])
    @test f.z[1:(live+1)] ≈
          (1 - θ) .* sol.z[1:(live+1), quiet] .+ θ .* sol.z[1:(live+1), quiet+1] rtol =
        1e-12
    @test all(isnan, f.z[(live+2):end])
    crossed = findfirst(k -> separated(sol.t[k], sol.t[k+1]), 1:(nt-1))
    @test crossed !== nothing
    t = (sol.t[crossed] + sol.t[crossed+1]) / 2
    err = try
        sol(t)
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("deactivation of cell", err)
    @test_throws ArgumentError sol(sol.t[end] + 1.0)
    # The solution's mask is the last event's again after a query.
    @test isequal(sol(sol.t[end]).T, sol.T[:, end])

    text = sprint(show, MIME"text/plain"(), sol)
    @test occursin("Outcome: none", text)
    @test occursin("Invocations: $(sol.statistics.invocations)", text)
    @test occursin("outcome :none", sprint(show, sol))
end

@testset "interpolation reads fields without evaluating boundary forcing" begin
    calls = Ref(0)
    refuse = Ref(false)
    flux = t -> begin
        refuse[] && error("boundary forcing is unavailable")
        calls[] += 1
        2.8e6
    end
    base = _ablator(12)
    problem = PyrolysisProblem(
        mesh = base.mesh,
        material = base.material,
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(flux), bottom = AdiabaticBC()),
            mass = base.bc_set.mass,
        ),
        T_initial = base.T_initial,
        ξ_initial = base.ξ_initial,
        tspan = base.tspan,
        output_times = base.output_times,
    )
    sol = Integration.solve(problem; use_ale = true, deactivation = true, _TOL...)
    @test !isempty(sol.events)
    mask = copy(sol.definition.layout.mask)
    n_calls = calls[]
    refuse[] = true
    fields = sol(first(sol.t))
    @test isequal(fields.T, sol.T[:, 1])
    @test calls[] == n_calls
    @test sol.definition.layout.mask == mask
end

@testset "succeeded and completed by return code and outcome" begin
    options = (; deactivation = true, _TOL...)
    ok = Integration.solve(_ablator(6; t_end = 0.1); options...)
    @test ok.retcode === :Success && succeeded(ok) && completed(ok)

    burned = Integration.solve(
        _ablator(4; L = 1e-3, t_end = 20.0, output_times = [0.0, 20.0]);
        use_ale = true,
        options...,
    )
    @test burned.retcode === :Terminated && burned.outcome === :burned_out
    @test succeeded(burned) && !completed(burned)

    # One fixed layer time, so the surface cells go one at a time before the
    # stop rather than thinning together.
    thin = Integration.solve(
        _ablator(6; t_end = 5.0);
        use_ale = true,
        min_thickness = 2e-3,
        correction = EquidistributionCorrection(τ = EQUIDISTRIBUTION_TIME),
        options...,
    )
    @test thin.retcode === :Terminated && thin.outcome === :min_thickness
    @test succeeded(thin) && !completed(thin)
    @test thin.extras.thickness_history[end] ≈ 2e-3 rtol = 1e-3
    # Cells went before the stop, so the thickness it ends on is the live
    # span, up to the outermost live node.
    live = thin.extras.live_cells[end]
    @test !isempty(thin.events) && live < 6
    @test thin.extras.thickness_history[end] == thin.z[live+1, end] - thin.z[1, end]

    void = Integration.solve(_ablator(6; from_bottom = true, t_end = 5.0); options...)
    @test void.retcode === :Terminated && void.outcome === :interior
    @test !succeeded(void) && !completed(void)

    stop = DiscreteCallback((u, t, integrator) -> t > 0.05, terminate!)
    user = Integration.solve(_ablator(6; t_end = 0.1); callback = stop, _TOL...)
    @test user.retcode === :Terminated && user.outcome === :none
    @test !succeeded(user) && !completed(user)

    failed = Integration.solve(_ablator(6; t_end = 0.1); maxiters = 3, _TOL...)
    @test failed.retcode !== :Success && failed.retcode !== :Terminated
    @test !succeeded(failed) && !completed(failed)
end

_digest(sol) = hash((sol.T, sol.m, sol.z, sol.t, [e.t for e in sol.events], sol.statistics))

@testset "the progress bar is inert: $(name)" for (name, policy) in (
    ("default", default_policy(default_linear_solver())),
    ("Rodas5P", rodas5p_policy(default_linear_solver())),
    ("FBDF", fbdf_policy(default_linear_solver())),
    ("KenCarp4", kencarp4_policy(default_linear_solver())),
)
    for (problem, options) in (
        (_ablator(8; t_end = 0.1), (;)),
        (_ablator(8; t_end = 0.4), (use_ale = true, deactivation = true)),
    )
        quiet = Integration.solve(problem; integrator_policy = policy, options..., _TOL...)
        drawn = redirect_stderr(devnull) do
            Integration.solve(
                problem;
                integrator_policy = policy,
                progress = true,
                options...,
                _TOL...,
            )
        end
        @test _digest(drawn) == _digest(quiet)
        @test drawn.retcode === quiet.retcode
    end
end

# A 2 cm × 1 cm slab of 4 × 3 cells of an inert solid heated on top.
_heated_box() = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4)),
    material = Material(
        name = :solid,
        components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        reactions = (),
    ),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = HeatFluxBC(2e4),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 20.0),
)

@testset "a schedule's count holds the end once, as a solve of two dimensions records it" begin
    schedule, count = Integration._Schedule, Integration._count
    @test count(schedule(0.25, (0.0, 1.0)), 1.0) == 5
    @test count(schedule([0.5, 1.0], (0.0, 1.0)), 1.0) == 2
    @test count(schedule([0.5], (0.0, 1.0)), 1.0) == 2
    @test count(schedule(Float64[], (0.0, 1.0)), 1.0) === nothing
    problem = _heated_box()
    for saveat in (5.0, 3.0, [7.5, 12.5], [0.0, 10.0, 20.0])
        sol = Integration.solve(problem; saveat)
        @test length(sol.t) ==
              length(snapshot_times(sol)) ==
              count(schedule(saveat, problem.tspan), problem.tspan[2])
    end
end

# The bytes one call of the output observer allocates at the integrator's step.
_observed_bytes(observer, integrator, method) =
    @allocated Integration._observe_outputs!(observer, integrator, method, 0)

@testset "a step that reaches no output time records nothing and allocates nothing" begin
    schedule, none_due = Integration._Schedule, Integration._none_due
    every = schedule(Float64[], (0.0, 1.0))
    listed = schedule([0.5, 1.0], (0.0, 1.0))
    @test !none_due(every, 1, 0.3)
    @test none_due(listed, 3, 0.7)
    @test none_due(listed, 1, 0.3)
    @test none_due(listed, 2, 0.7)
    @test !none_due(listed, 1, 0.5)
    @test !none_due(listed, 2, 1.0)
    # An observer that records at the end alone, called at every accepted step
    # before the end from a callback of a solve of two dimensions.
    problem = _heated_box()
    cp = setup(problem)
    observer = Integration._OutputObserver(
        cp,
        [problem.tspan[2]],
        nothing,
        nothing,
        nothing,
        nothing,
        nothing,
        Pyrolysis.Outputs.ProbeLocation[],
    )
    method = Integration.MethodDerivative(cp.u0, Integration._algebraic_rows(cp.def, cp.T0))
    bytes = Int[]
    observe = DiscreteCallback(
        (u, t, integrator) -> t < problem.tspan[2],
        integrator -> push!(bytes, _observed_bytes(observer, integrator, method));
        save_positions = (false, false),
    )
    sol = integrate(cp; callback = observe)
    @test sol.retcode === :Success
    @test !isempty(bytes) && length(bytes) == sol.statistics.accepted - 1
    @test all(==(0), bytes)
    @test isempty(observer.t) && isempty(snapshot_times(observer.store))
end
