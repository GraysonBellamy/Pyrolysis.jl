using Test
using Pyrolysis
using Pyrolysis.Materials: DepletionLimiter, SURFACE_ABSORPTION
using Pyrolysis.Materials: RADIATIVE_TRANSFER, STEFAN_BOLTZMANN
using Pyrolysis.States
using Pyrolysis.States: n_cells, n_nodes
using Pyrolysis.Integration
using Pyrolysis.Integration: setup, kencarp4_policy, rodas5p_policy, fbdf_policy
using Pyrolysis.Integration: DomainCheck, NewtonCap, cap_step!, FAILURE_MEMORY_GROWTH
using Pyrolysis.Integration: FAILURE_MEMORY_STEPS
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian: jacobian!, jac_prototype
using Pyrolysis.Physics: TransportFailure
import OrdinaryDiffEq
using OrdinaryDiffEq: ODEProblem, DiscreteCallback, CallbackSet, init, step!
using OrdinaryDiffEq: derivative_discontinuity!
using OrdinaryDiffEqSDIRK: KenCarp4
using OrdinaryDiffEq.SciMLBase: get_proposed_dt
using LinearSolve: LinearSolve, KLUFactorization, UMFPACKFactorization
using SparseArrays
import ForwardDiff
import LinearAlgebra
using LinearAlgebra: BLAS

# A decomposing slab whose char is lighter than the virgin solid (the mesh
# moves), porous with intrinsic densities, permeable when `κ > 0`, and
# absorbing in depth when `radiating`.
function _slab(n; κ = 0.0, radiating = false)
    virgin = SolidComponent(
        :virgin,
        ρ = 1100.0,
        c = (900.0, 1.5),
        k = (0.2, 2e-4),
        ε = 0.8,
        α = radiating ? 1.5 : 0.0,
        λ = 3e-6,
        ρ_intrinsic = 1400.0,
    )
    char = SolidComponent(
        :char,
        ρ = 300.0,
        c = 1100.0,
        k = 0.1,
        ε = 0.95,
        α = radiating ? 20.0 : 0.0,
        λ = 3e-5,
        κ = κ,
        ρ_intrinsic = 1800.0,
    )
    gas = GaseousComponent(:gas, M = 0.03, c = 1100.0, k = 0.03)
    mat = Material(
        name = :slab,
        mixing = MaterialMixing(κ = PARALLEL),
        components = (virgin, char, gas),
        reactions = (
            Reaction(:pyro, 1 => (2, 3); A = 5e9, E = 1.4e5, h = 8e5, yields = (0.3, 0.7)),
        ),
        depletion_limiter = DepletionLimiter(threshold = 1.0),
    )
    top = radiating ? RadiativeFluxBC(3e4) : HeatFluxBC(3e4)
    return PyrolysisProblem(
        mesh = stretched_mesh(0.01, n, 1.15),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = top, bottom = DirichletThermalBC(500.0)),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (gas = 1.0,)),
                ),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = z -> 500.0 + 4e4 * z,
        ξ_initial = [z -> 1100.0 * (1 - 30z), z -> 300.0 * 30z, z -> 0.5],
        tspan = (0.0, 10.0),
    )
end

# The slab's material on a fixed section of `nx × ny` cells, 1 cm high, heated
# on top, its gas leaving there; permeable (Darcy) when `κ > 0`.
function _section(nx, ny; κ = 0.0)
    line = _slab(ny; κ)
    return PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 0.01nx / ny; length = nx + 1),
            range(0.0, 0.01; length = ny + 1),
        ),
        material = line.material,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = HeatFluxBC(3e4),
                bottom = DirichletThermalBC(500.0),
                left = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (gas = 1.0,)),
                ),
                bottom = ImpermeableBC(),
                left = ImpermeableBC(),
                right = ImpermeableBC(),
            ),
        ),
        T_initial = x -> 500.0 + 4e4 * x[2],
        ξ_initial = [x -> 1100.0 * (1 - 30x[2]), x -> 300.0 * 30x[2], x -> 0.5],
        tspan = (0.0, 10.0),
    )
end

# A section of `nx × ny` cells of an inert solid heated on top: no gas.
_inert_section(nx, ny) = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = nx + 1), range(0.0, 0.01; length = ny + 1)),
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

# A wood that chars on `mesh`, heated on top, its gas leaving where it forms: the
# mesh may move with the solid.
_charring(mesh) = PyrolysisProblem(
    mesh = mesh,
    material = Material(
        name = :wood,
        components = (
            SolidComponent(
                :wood,
                ρ = 500.0,
                c = 1500.0,
                k = 0.15,
                ε = 0.9,
                λ = 0.0,
                ρ_intrinsic = 1500.0,
            ),
            SolidComponent(
                :char,
                ρ = 150.0,
                c = 1100.0,
                k = 0.08,
                ε = 0.95,
                λ = 0.0,
                ρ_intrinsic = 1800.0,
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
    ),
    bc_set = BoundaryConditionSet(
        thermal = (top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),),
    ),
    T_initial = x -> 600.0 + 2e4 * x[end],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
)

# The nodes of `n` equal cells over `ℓ`, and the wood on a slab of `nx × nz` cells
# whose columns stand on its bottom.
_nodes(n, ℓ) = range(0.0, ℓ; length = n + 1)
_charring_slab(nx, nz) = _charring(box_mesh(_nodes(nx, 0.02), _nodes(nz, 0.01)))

# A domain rejection reaches FBDF between two accepted steps: the history it
# keeps there must survive for the next proposal, which the floor on
# OrdinaryDiffEqBDF guarantees.
@testset "FBDF continues after a single domain rejection" begin
    function f!(du, u, p, t)
        du[1] = -50.0 * (u[1] - cos(t))
        du[2] = -0.5 * (u[2] - sin(t)) + 0.1 * u[1]
        return nothing
    end
    ode = ODEProblem(f!, [1.0, 0.0], (0.0, 20.0))
    fired = Ref(false)
    reject_once = (u, p, t) -> !fired[] && t > 5.0 ? (fired[] = true) : false
    sol = OrdinaryDiffEq.solve(
        ode,
        fbdf_policy(LinearSolve.LUFactorization()).alg;
        isoutofdomain = reject_once,
        reltol = 1e-6,
        abstol = 1e-8,
    )
    @test fired[]
    @test OrdinaryDiffEq.SciMLBase.successful_retcode(sol)
    @test sol.t[end] == 20.0
end

@testset "a policy names a known restart and flag rule" begin
    alg = OrdinaryDiffEq.Rodas5P()
    @test IntegratorPolicy(alg, :forced_dt, :keep, 1e-6).restart === :forced_dt
    @test IntegratorPolicy(alg, :heuristic, :clear, 1e-6).restart === :heuristic
    @test rodas5p_policy(KLUFactorization()).restart === :heuristic
    @test default_policy(KLUFactorization()).restart === :heuristic
    @test_throws ArgumentError IntegratorPolicy(alg, :immediate, :keep, 1e-6)
    @test_throws ArgumentError IntegratorPolicy(alg, :solver_chosen, :raise, 1e-6)
    @test_throws ArgumentError rodas5p_policy(KLUFactorization(); restart = :immediate)
end

@testset "domain check: admissibility, porosity and constraint residuals" begin
    cp = setup(
        _slab(6; κ = 1e-12, radiating = true);
        use_ale = true,
        radiation_model = RADIATIVE_TRANSFER,
    )
    layout = cp.def.layout
    check = DomainCheck(cp; max_consecutive = 3)
    m = check.monitor
    @test !check(cp.u0, nothing, 0.0)
    @test m.last <= 1e-3
    # Crossed nodes.
    u = copy(cp.u0)
    u[position_index(layout, 3)] = u[position_index(layout, 2)]
    @test check(u, nothing, 0.0)
    @test m.rejections == 1
    # A porosity below zero: more virgin solid than its intrinsic density fits.
    u = copy(cp.u0)
    V = cp.def.setup.reference.volume[2]
    u[mass_index(layout, 2, 1)] = 1.2 * 1400.0 * V
    @test check(u, nothing, 0.0)
    # A velocity off its balance row, and a radiation flux off its row.
    for row in (velocity_index(layout, 4), radiation_index(layout, 2, 1))
        u = copy(cp.u0)
        u[row] += 1e3 * cp.abstol[row] / cp.reltol
        @test check(u, nothing, 0.0)
        @test m.last > 1
        @test !check(cp.u0, nothing, 0.0)
    end
    # After `max_consecutive` constraint rejections the state is accepted and
    # the monitor marked failed, for the observer to end the solve.
    u = copy(cp.u0)
    row = velocity_index(layout, 6)
    u[row] += 1e3 * cp.abstol[row] / cp.reltol
    @test all(_ -> check(u, nothing, 0.0), 1:3)
    @test !check(u, nothing, 0.0)
    @test m.failed
    @test occursin("consecutive", m.message)
end

# Under radiative transfer a radiation row is tested against its own flux. A
# deck that starts at its surroundings' temperature has a tolerance scale of
# σT∞⁴; heated to 900 K without radiation its rows carry the cells' emission,
# eighty times that, and a defect ten times the scale's bound is within the
# rows' own relative tolerance, while one a thousand times their own flux's
# share is not.
@testset "domain check: radiation rows against their own flux" begin
    problem = PyrolysisProblem(
        mesh = stretched_mesh(0.01, 6, 1.15),
        material = _slab(6; radiating = true).material,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = HeatFluxBC(3e4) + RadiativeBC(T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
        ),
        T_initial = z -> 300.0,
        tspan = (0.0, 10.0),
    )
    cp = setup(problem; radiation_model = RADIATIVE_TRANSFER)
    def, ws, layout = cp.def, cp.ws, cp.def.layout
    row = radiation_index(layout, 4, 1)
    q_scale = cp.abstol[row] / cp.reltol
    @test q_scale ≈ STEFAN_BOLTZMANN * 300.0^4 rtol = 1e-12
    check = DomainCheck(cp; max_consecutive = 3)
    @test !check(cp.u0, nothing, 0.0)
    hot = copy(cp.u0)
    for i = 1:6
        hot[energy_index(layout, i)] = 900.0
    end
    Integration._consistent_radiation!(hot, def, ws, 0.0)
    @test !check(hot, nothing, 0.0)
    @test hot[row] > 50 * q_scale
    u = copy(hot)
    u[row] += 20 * cp.reltol * q_scale
    @test (u[row] - hot[row]) / (cp.reltol * q_scale + cp.abstol[row]) > 1
    @test !check(u, nothing, 0.0)
    @test check.monitor.last < 1
    u[row] = hot[row] + 1e3 * cp.reltol * hot[row]
    @test check(u, nothing, 0.0)
    @test check.monitor.last > 1
end

# Beam rows are checked as the thermal rows are, against their own flux and
# their tolerance: a defect ten times that bound is rejected, a tenth of it
# is not.
@testset "domain check: beam rows against their own flux" begin
    problem = PyrolysisProblem(
        mesh = stretched_mesh(0.01, 6, 1.15),
        material = _slab(6; radiating = true).material,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(3e4; distribution = Collimated()) +
                      RadiativeBC(T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
        ),
        T_initial = z -> 300.0,
        tspan = (0.0, 10.0),
    )
    cp = setup(problem; radiation_model = RADIATIVE_TRANSFER)
    layout = cp.def.layout
    @test radiation_rows(layout) == 3
    check = DomainCheck(cp; max_consecutive = 3)
    @test !check(cp.u0, nothing, 0.0)
    row = radiation_index(layout, 4, 3)
    @test cp.u0[row] > 0
    bound = cp.reltol * cp.u0[row] + cp.abstol[row]
    u = copy(cp.u0)
    u[row] += 0.1 * bound
    @test !check(u, nothing, 0.0)
    u[row] = cp.u0[row] + 10 * bound
    @test check(u, nothing, 0.0)
    @test check.monitor.last > 1
end

@testset "domain check: a proposal the error test rejects is left to it" begin
    cp = setup(
        _slab(6; radiating = true);
        use_ale = true,
        radiation_model = RADIATIVE_TRANSFER,
    )
    layout = cp.def.layout
    check = DomainCheck(cp)
    u = copy(cp.u0)
    u[position_index(layout, 3)] = u[position_index(layout, 2)]
    ode = ODEProblem((du, x, p, t) -> fill!(du, 0.0), [0.0], (0.0, 1.0))
    integrator = init(ode, OrdinaryDiffEq.Rodas5P())
    Integration.bind_error_test!(check, integrator)
    OrdinaryDiffEq.OrdinaryDiffEqCore.set_EEst!(integrator, 2.0)
    @test !check(u, nothing, 0.0)
    @test check.monitor.rejections == 0
    OrdinaryDiffEq.OrdinaryDiffEqCore.set_EEst!(integrator, 0.5)
    @test check(u, nothing, 0.0)
    @test check.monitor.rejections == 1
end

@testset "the step observer ends the solve once the domain test gave up" begin
    ode = ODEProblem((du, x, p, t) -> fill!(du, -1.0), [1.0], (0.0, 1.0))
    integrator = init(ode, OrdinaryDiffEq.Rodas5P())
    m = Integration.ConstraintMonitor()
    m.failed = true
    m.message = "a constraint residual stayed above its tolerance"
    @test_logs (:warn, r"constraint residual stayed above") Integration._observe!(
        integrator,
        m,
        NewtonCap(),
        rodas5p_policy(KLUFactorization()),
        u -> 0,
    )
    @test integrator.sol.retcode == OrdinaryDiffEq.ReturnCode.Failure
end

# A 1 mm inert slab losing 500 kW/m² through its top: its sensible energy is
# gone at 0.6 s, and no physical state lies beyond.
function _cooling_slab()
    solid = SolidComponent(:solid; ρ = 1000.0, c = 1000.0, k = 1.0)
    return PyrolysisProblem(
        mesh = uniform_mesh(0.001, 1),
        material = Material(name = :cooling, components = (solid,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(-5e5), bottom = AdiabaticBC()),
        ),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 1000.0],
        tspan = (0.0, 1.0),
        dt_initial = 0.01,
        output_times = [0.0, 0.5, 1.0],
    )
end

@testset "a cell at or below absolute zero is inadmissible: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    cp = setup(_cooling_slab(); energy_state = energy)
    def, layout = cp.def, cp.def.layout
    m = (cp.u0[mass_index(layout, 1, 1)],)
    function at(T)
        u = copy(cp.u0)
        u[energy_index(layout, 1)] =
            energy_state_value(energy_state(layout), def.setup, T, m, 1)
        return u
    end
    @test below_absolute_zero(at(1.0), layout, def.setup) == 0
    @test below_absolute_zero(at(0.0), layout, def.setup) == 1
    @test inadmissible(at(-10.0), layout, def.setup, cp.abstol)
    # The raw-state test agrees with the inversion, which the trial
    # temperature keeps evaluable.
    du = zeros(length(cp.u0))
    residual!(du, at(-10.0), def, 0.0, cp.ws)
    @test cp.ws.derived.T[1] ≈ -10.0 rtol = 1e-10
    @test all(isfinite, du)
    check = DomainCheck(cp)
    @test check(at(-10.0), nothing, 0.0)
    @test check.monitor.cold == 1
    @test !check(cp.u0, nothing, 0.0)
    @test check.monitor.cold == 0
    @test_throws ArgumentError integrate(cp; u0 = at(-10.0))

    # Adaptive steps stop where the energy runs out, and say why.
    sol = @test_logs (:warn, r"absolute zero") match_mode = :any integrate(cp)
    @test sol.retcode !== :Success
    @test 0.55 < sol.t[end] <= 0.6 + 1e-9
    @test minimum(sol.T) > 0
    # A fixed step, which the domain test never sees, ends the solve at the
    # first accepted state below zero.
    sol = @test_logs (:warn, r"absolute zero") match_mode = :any integrate(
        cp;
        adaptive = false,
        dt = 0.07,
    )
    @test sol.retcode === :Failure
    @test sol.t[end] ≈ 0.63
end

# Stiff scalar relaxation towards 1: after the transient the controller grows
# the step by the largest factor it allows. The first right-hand side past
# `t_fail` returns NaN, which fails that stage's Newton once.
function _relaxation_problem(; t_fail = Inf)
    armed = Ref(isfinite(t_fail))
    f(u, p, t) =
        if armed[] && t > t_fail
            armed[] = false
            oftype(u, NaN)
        else
            -50.0 * (u - 1.0) * (1.0 + u^2)
        end
    return ODEProblem(f, 0.0, (0.0, 20.0))
end

_cap_callback(cap) = DiscreteCallback(
    (u, t, integ) -> true,
    integ -> (cap_step!(integ, cap); derivative_discontinuity!(integ, true));
    save_positions = (false, false),
)

@testset "Newton-failure step cap" begin
    g, M = FAILURE_MEMORY_GROWTH, FAILURE_MEMORY_STEPS
    @test g == 1.25
    @test M == 20
    integ = init(
        _relaxation_problem(t_fail = 0.2),
        KenCarp4();
        callback = _cap_callback(NewtonCap()),
        abstol = 1e-8,
        reltol = 1e-6,
    )
    rows = NamedTuple{(:dt, :proposed, :nlfail),Tuple{Float64,Float64,Int}}[]
    while integ.t < 20.0 && length(rows) < 400
        step!(integ)
        push!(
            rows,
            (
                dt = integ.t - integ.tprev,
                proposed = get_proposed_dt(integ),
                nlfail = integ.stats.nnonlinconvfail,
            ),
        )
    end
    i_fail = findfirst(r -> r.nlfail > 0, rows)
    @test i_fail !== nothing
    cap = g * rows[i_fail].dt
    for i = i_fail:(i_fail+M-1)
        @test rows[i].proposed <= cap * (1 + 1e-12)
    end
    @test any(i -> rows[i].proposed == cap, i_fail:(i_fail+M-1))
    @test rows[i_fail+M].proposed > cap

    # Without a failure the trajectory is the free one.
    kw = (; abstol = 1e-8, reltol = 1e-6)
    noop = DiscreteCallback(
        (u, t, integ) -> true,
        integ -> derivative_discontinuity!(integ, true);
        save_positions = (false, false),
    )
    free = OrdinaryDiffEq.solve(_relaxation_problem(), KenCarp4(); callback = noop, kw...)
    capped = OrdinaryDiffEq.solve(
        _relaxation_problem(),
        KenCarp4();
        callback = _cap_callback(NewtonCap()),
        kw...,
    )
    @test free.stats.nnonlinconvfail == 0
    @test capped.t == free.t
    @test capped.u == free.u
end

# A slab that converts at the same rate everywhere: isothermal, uniform, the
# activation energy zero, so its thickness follows the conversion exactly.
function _uniform_slab(n)
    a = SolidComponent(:a, φ = 0.25, λ = 0.0, ρ = 1000.0, c = 1000.0, k = 0.5)
    b = SolidComponent(:b, φ = 0.25, λ = 0.0, ρ = 400.0, c = 1000.0, k = 0.5)
    g = GaseousComponent(:g, M = 0.03, c = 1000.0, k = 0.03)
    mat = Material(
        name = :uniform,
        components = (a, b, g),
        reactions = (
            Reaction(:r, 1 => (2, 3); A = 0.5, E = 0.0, h = 0.0, yields = (0.5, 0.5)),
        ),
        depletion_limiter = DepletionLimiter(enabled = false),
    )
    return PyrolysisProblem(
        mesh = stretched_mesh(0.02, n, 1.1),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = DirichletThermalBC(400.0), bottom = DirichletThermalBC(400.0)),
        ),
        T_initial = z -> 400.0,
        ξ_initial = [z -> 1000.0, z -> 0.0, z -> 0.0],
        tspan = (0.0, 4.0),
    )
end

@testset "integrator policies: $name, $(energy) form" for (name, policy) in (
        ("KenCarp4", kencarp4_policy(KLUFactorization())),
        ("Rodas5P", rodas5p_policy(KLUFactorization())),
        (
            "Rodas5P, forced restart",
            rodas5p_policy(KLUFactorization(); restart = :forced_dt),
        ),
        (
            "Rodas5P, solver-chosen restart",
            rodas5p_policy(KLUFactorization(); restart = :solver_chosen),
        ),
        ("FBDF", fbdf_policy(KLUFactorization())),
    ),
    energy in (:temperature, :enthalpy)

    @test policy.restart in (:solver_chosen, :forced_dt, :heuristic)
    sol = Integration.solve(
        _uniform_slab(6);
        energy_state = energy,
        use_ale = true,
        abstol = 1e-10,
        reltol = 1e-9,
        saveat = [0.0, 1.0, 2.0, 4.0],
        integrator_policy = policy,
    )
    @test sol.retcode === :Success
    L0 = sol.extras.thickness_history[1]
    for (k, t) in enumerate(sol.t)
        X = 1 - exp(-0.5t)
        @test sol.extras.thickness_history[k] / L0 ≈ 1 + (0.5 * 1000 / 400 - 1) * X rtol =
            1e-6
    end
    @test sol.statistics.largest_constraint_residual <= 1
end

# Two decks that differ in component count, property types, reactions,
# boundary conditions, radiation model and gas transport.
function _plain_deck()
    mat = Material(
        name = :plain_deck,
        components = (
            SolidComponent(
                :resin,
                φ = 0.3,
                ρ = 1300.0,
                c = 1700.0,
                k = 0.20,
                ε = 0.9,
                λ = 2e-5,
            ),
            GaseousComponent(:vapor, M = 0.080, c = 1400.0, k = 0.03),
        ),
        reactions = (Reaction(:cure, 1 => 2, A = 1e12, E = 1.6e5, h = 300e3),),
    )
    return PyrolysisProblem(
        mesh = uniform_mesh(5e-3, 8),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = HeatFluxBC(40e3) + RadiativeBC(T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
            mass = (
                top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
                bottom = ImpermeableBC(),
            ),
        ),
        tspan = (0.0, 5.0),
        output_times = [0.0, 5.0],
    )
end

# Under radiative transfer (`transfer`) its back is open to surroundings at the
# back cell's emissivity and its heater has the given `distribution`.
function _rich_deck(; distribution = Diffuse())
    virgin = SolidComponent(
        :virgin,
        ρ = 500.0,
        c = CallableProperty(T -> 1500.0 + 0.5 * (T - 300.0)),
        k = CallableProperty(T -> 0.15 * (T / 300.0)^0.5),
        ε = 0.9,
        α = 5.0,
        κ = 1e-14,
        ρ_intrinsic = 1500.0,
        λ = 1e-5,
    )
    char = SolidComponent(
        :char,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        α = 5.0,
        κ = 1e-12,
        ρ_intrinsic = 1500.0,
        λ = 1e-5,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    mat = Material(
        name = :rich_deck,
        components = (virgin, char, gas),
        reactions = (
            Reaction(
                :pyrolysis,
                1 => (2, 3);
                A = 1e10,
                E = 150e3,
                h = 300e3,
                yields = (0.25, 0.75),
            ),
        ),
    )
    return PyrolysisProblem(
        mesh = uniform_mesh(0.01, 8),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(50e3; distribution) +
                      RadiativeBC(T_inf = 300.0) +
                      ConvectiveBC(h = 10.0, T_inf = 300.0),
                bottom = RadiativeBC(T_inf = 300.0),
            ),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (gas = 1.0,)),
                ),
                bottom = ImpermeableBC(),
            ),
        ),
        tspan = (0.0, 5.0),
        output_times = [0.0, 5.0],
    )
end

# The integrator's type at the first step; every solve gets a probe of the
# same type.
function _solve_types(problem; kw...)
    seen = DataType[]
    probe = DiscreteCallback(
        (u, t, integrator) -> isempty(seen),
        integrator -> push!(seen, typeof(integrator));
        save_positions = (false, false),
    )
    sol = Integration.solve(problem; callback = probe, kw...)
    @test sol.retcode === :Success
    return only(seen), typeof(sol.raw_solution)
end

# On a fixed mesh radiative transfer adds algebraic rows, and so a mass
# matrix: a different solver configuration, compared with itself.
@testset "the integrator's type does not depend on the problem: $name" for (
    name,
    plain,
    rich,
) in (
    ("fixed mesh", (;), (radiation_model = SURFACE_ABSORPTION,)),
    (
        "fixed mesh with radiative transfer",
        (radiation_model = RADIATIVE_TRANSFER,),
        (radiation_model = RADIATIVE_TRANSFER,),
    ),
    (
        "moving mesh",
        (use_ale = true,),
        (use_ale = true, radiation_model = RADIATIVE_TRANSFER),
    ),
    (
        "moving mesh with deactivation",
        (use_ale = true, deactivation = true),
        (use_ale = true, radiation_model = RADIATIVE_TRANSFER, deactivation = true),
    ),
)
    integrator_plain, solution_plain = _solve_types(_plain_deck(); plain...)
    integrator_rich, solution_rich = _solve_types(_rich_deck(); rich...)
    @test integrator_plain === integrator_rich
    @test solution_plain === solution_rich
end

# The number of radiation rows per face (two for a diffuse heater, one more
# per beam) leaves the integrator and the solution of each mesh's
# configuration unchanged.
@testset "the integrator's type does not depend on the radiation rows: $name" for (
    name,
    options,
) in (
    ("fixed mesh", (;)),
    ("moving mesh", (use_ale = true,)),
    ("moving mesh with deactivation", (use_ale = true, deactivation = true)),
)
    reference = _solve_types(_rich_deck(); options..., radiation_model = RADIATIVE_TRANSFER)
    for distribution in (Collimated(), Cone(0.35, 1.27))
        @test _solve_types(
            _rich_deck(; distribution);
            options...,
            radiation_model = RADIATIVE_TRANSFER,
        ) === reference
    end
end

@testset "a read-only user callback leaves every policy's trajectory unchanged" begin
    problem = _uniform_slab(12)
    probe = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> nothing;
        save_positions = (false, false),
    )
    for policy in (
        rodas5p_policy(KLUFactorization()),
        kencarp4_policy(KLUFactorization()),
        fbdf_policy(KLUFactorization()),
    )
        kwargs = (
            use_ale = true,
            integrator_policy = policy,
            saveat = Float64[],
            abstol = 1e-8,
            reltol = 1e-6,
        )
        plain = Integration.solve(problem; kwargs...)
        @test plain.retcode === :Success
        for callback in (probe, CallbackSet(probe))
            probed = Integration.solve(problem; kwargs..., callback)
            @test probed.raw_solution.t == plain.raw_solution.t
            @test probed.raw_solution.u == plain.raw_solution.u
            @test probed.statistics.accepted == plain.statistics.accepted
            @test probed.statistics.rhs_evaluations == plain.statistics.rhs_evaluations
        end
    end
end

@testset "repeated solves are bit-identical under each linear solver" begin
    problem = _uniform_slab(12)
    for linear_solver in
        (StructuredKLU(), StructuredUMFPACK(), KLUFactorization(), UMFPACKFactorization())
        sols = [
            Integration.solve(
                problem;
                use_ale = true,
                integrator_policy = default_policy(linear_solver),
                saveat = Float64[],
                abstol = 1e-8,
                reltol = 1e-6,
            ) for _ = 1:2
        ]
        @test sols[1].retcode === :Success
        @test sols[2].raw_solution.t == sols[1].raw_solution.t
        @test sols[2].raw_solution.u == sols[1].raw_solution.u
        @test sols[2].statistics.accepted == sols[1].statistics.accepted
    end
end

# Radiative transfer adds the radiation rows, and on a fixed mesh a mass
# matrix: a solver configuration of its own on each mesh.
@testset "repeated solves with radiative transfer are bit-identical under each linear solver: use_ale = $ale" for ale in
                                                                                                                  (
    false,
    true,
)

    problem = _slab(12; radiating = true)
    for linear_solver in (StructuredKLU(), KLUFactorization(), UMFPACKFactorization())
        sols = [
            Integration.solve(
                problem;
                use_ale = ale,
                radiation_model = RADIATIVE_TRANSFER,
                integrator_policy = default_policy(linear_solver),
                saveat = Float64[],
                abstol = 1e-8,
                reltol = 1e-6,
            ) for _ = 1:2
        ]
        @test sols[1].retcode === :Success
        @test sols[2].raw_solution.t == sols[1].raw_solution.t
        @test sols[2].raw_solution.u == sols[1].raw_solution.u
        @test sols[2].statistics.accepted == sols[1].statistics.accepted
    end
end

# An ablating solid heated at the top, its heat capacity rising with the
# temperature so that the caloric inversion is nonlinear: its cells thin and
# deactivate.
function _ablating(n)
    ρ, c, k = 1000.0, 1000.0, 1.0
    R, E, Tp, T0 = 8.314462618, 1.0e5, 700.0, 300.0
    v = 2.0e-3
    A = v^2 * E * (Tp - T0) * exp(E / (R * Tp)) / (k / (ρ * c) * R * Tp^2)
    mat = Material(
        name = :ablator,
        components = (
            SolidComponent(
                :solid,
                φ = 0.3,
                ρ = ρ,
                c = PolynomialProperty((700.0, 0.8, -1e-4)),
                k = k,
                λ = 1e-6,
            ),
            GaseousComponent(:gas, M = 0.05, c = c, k = 0.02),
        ),
        reactions = (Reaction(:ablate, 1 => 2; A = A, E = E, h = 1.0e6),),
    )
    return PyrolysisProblem(
        mesh = uniform_mesh(3e-3, n),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(2.8e6), bottom = AdiabaticBC()),
            mass = (
                top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = z -> T0 + 1e5 * z,
        ξ_initial = [z -> ρ, z -> 0.0],
        tspan = (0.0, 0.8),
    )
end

@testset "every integration starts the caloric inversion from the set-up temperatures" begin
    problem = _ablating(30)
    kw = (energy_state = :enthalpy, use_ale = true, deactivation = true)
    cp = setup(problem; kw...)
    @test cp.ws.T_warm == cp.T0
    once = integrate(cp; saveat = Float64[])
    @test !isempty(once.events)
    # An evaluation outside the integrator, at enthalpies 1 % above the initial
    # ones, moves the inversion's starting point.
    layout = cp.def.layout
    v = copy(cp.u0)
    for i in eachindex(cp.T0)
        v[energy_index(layout, i)] *= 1.01
    end
    residual!(similar(v), v, cp.def, 0.0, cp.ws)
    @test cp.ws.T_warm != cp.T0
    again = integrate(cp; saveat = Float64[])
    fresh = integrate(setup(problem; kw...); saveat = Float64[])
    for sol in (again, fresh)
        @test sol.raw_solution.t == once.raw_solution.t
        @test sol.raw_solution.u == once.raw_solution.u
    end
end

@testset "the structured KLU factors the union of W's nonzeros" begin
    # A prototype with a full diagonal and two off-diagonal entries per column.
    n = 6
    rows = Int[]
    cols = Int[]
    for j = 1:n, i in (j - 1, j, j + 1)
        1 <= i <= n && (push!(rows, i); push!(cols, j))
    end
    prototype = sparse(rows, cols, ones(length(rows)), n, n)
    tridiagonal(lower, upper) = sparse(
        vcat(1:n, 2:n, 1:(n-1)),
        vcat(1:n, 1:(n-1), 2:n),
        vcat(fill(4.0, n), lower, upper),
        n,
        n,
    )
    b = collect(1.0:n)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), StructuredKLU())
    c = cache.cacheval
    @test c isa Integration.StructuredCache
    @test nnz(c.union) == n
    # The first W grows the union by its nonzeros; a stored zero stays out.
    W1 = tridiagonal(fill(-1.0, n - 1), vcat(0.0, fill(-1.0, n - 2)))
    cache.A = W1
    @test LinearSolve.solve!(cache).u ≈ Matrix(W1) \ b
    @test c.growths == 1
    @test nnz(c.union) == nnz(dropzeros(W1))
    # A W within the union refactors without growing it.
    W2 = tridiagonal(fill(-0.5, n - 1), vcat(0.0, fill(-2.0, n - 2)))
    cache.A = W2
    @test LinearSolve.solve!(cache).u ≈ Matrix(W2) \ b
    @test c.growths == 1
    # A nonzero outside the union grows it once more, to the prototype here.
    W3 = tridiagonal(fill(-1.0, n - 1), fill(-1.0, n - 1))
    cache.A = W3
    @test LinearSolve.solve!(cache).u ≈ Matrix(W3) \ b
    @test c.growths == 2
    @test nnz(c.union) == nnz(prototype)
    # An entry outside the prototype is an error.
    cache.A = sparse([1, n], [n, 1], [1.0, 1.0], n, n) + W3
    @test_throws ErrorException LinearSolve.solve!(cache)
end

@testset "the structured KLU factors every W on the union as it stands" begin
    # A union whose first W holds stored zeros, then a growth, then a W with as
    # many nonzeros in other places: a reduction of the stored zeros inside the
    # inner KLU would refactor that W on the structure of the one before.
    n = 8
    tridiagonal(diagonal, lower, upper) = sparse(
        vcat(1:n, 2:n, 1:(n-1)),
        vcat(1:n, 1:(n-1), 2:n),
        vcat(diagonal, lower, upper),
        n,
        n,
    )
    prototype = tridiagonal(ones(n), ones(n - 1), ones(n - 1))
    sequence = (
        tridiagonal(
            vcat(0.0, 0.0, fill(4.0, n - 2)),
            vcat(1.0, zeros(n - 2)),
            vcat(1.0, zeros(n - 2)),
        ),
        tridiagonal(
            vcat(0.0, 0.0, fill(4.0, n - 2)),
            vcat(1.0, zeros(n - 2)),
            vcat(1.0, 0.0, -1.0, zeros(n - 4)),
        ),
        tridiagonal(
            vcat(2.0, 2.0, fill(4.0, n - 2)),
            zeros(n - 1),
            vcat(0.0, 0.0, -1.0, zeros(n - 4)),
        ),
    )
    b = collect(1.0:n)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), StructuredKLU())
    for W in sequence
        cache.A = W
        @test LinearSolve.solve!(cache).u ≈ Matrix(W) \ b
    end
    @test cache.cacheval.growths == 2
end

# The structured solvers. The split solve is given no unknown of a mesh here, so that
# its physics block is the whole union.
const _STRUCTURED = (StructuredKLU(), StructuredUMFPACK(), SplitUMFPACK())

# Whether `u` is LAPACK's dense solution of `W u = b` to 1e-12 relative: a sparse
# LU of these small matrices is exact to a few units of round-off.
_solves(u, W, b) =
    LinearAlgebra.norm(u - Matrix(W) \ b) <= 1e-12 * LinearAlgebra.norm(Matrix(W) \ b)

@testset "the structured solvers factor every W on the union as it stands: $(alg)" for alg in
                                                                                       _STRUCTURED

    n = 8
    tridiagonal(diagonal, lower, upper) = sparse(
        vcat(1:n, 2:n, 1:(n-1)),
        vcat(1:n, 1:(n-1), 2:n),
        vcat(diagonal, lower, upper),
        n,
        n,
    )
    prototype = tridiagonal(ones(n), ones(n - 1), ones(n - 1))
    sequence = (
        tridiagonal(
            vcat(0.0, 0.0, fill(4.0, n - 2)),
            vcat(1.0, zeros(n - 2)),
            vcat(1.0, zeros(n - 2)),
        ),
        tridiagonal(
            vcat(0.0, 0.0, fill(4.0, n - 2)),
            vcat(1.0, zeros(n - 2)),
            vcat(1.0, 0.0, -1.0, zeros(n - 4)),
        ),
        tridiagonal(
            vcat(2.0, 2.0, fill(4.0, n - 2)),
            zeros(n - 1),
            vcat(0.0, 0.0, -1.0, zeros(n - 4)),
        ),
    )
    b = collect(1.0:n)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), alg)
    @test cache.cacheval isa Integration.StructuredCache
    # The union by hand: the diagonal, then the first W's two corner entries,
    # then the second's entry at (3, 4); the third is within it.
    for (k, W) in enumerate(sequence)
        cache.A = W
        sol = LinearSolve.solve!(cache)
        @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
        @test _solves(sol.u, W, b)
        @test cache.cacheval.growths == min(k, 2)
        @test nnz(cache.cacheval.union) == (n + 2, n + 3, n + 3)[k]
    end
end

# The place of entry `(i, j)` in the stored order of `A`.
_place(A, i, j) = only(k for k in nzrange(A, j) if rowvals(A)[k] == i)

# The stored values of `W` in the stored order of `prototype`, zero where `W`
# stores no entry.
function _over(prototype, W)
    v = zeros(nnz(prototype))
    for (i, j, x) in zip(findnz(W)...)
        v[_place(prototype, i, j)] = x
    end
    return v
end

@testset "the union holds W's values on the entries that counted, in the prototype's order: $(alg)" for alg in
                                                                                                        _STRUCTURED

    # A prototype of two entries each side of the diagonal, and four W on its
    # structure, each a diagonal of 4 with the entries named and stored zeros
    # elsewhere: two growths, a W within the union that is zero on two of its
    # entries, and a third growth. In columns 1 and 4 an entry outside the union
    # lies between or before those inside it.
    n = 6
    prototype = sparse([abs(i - j) <= 2 ? 1.0 : 0.0 for i = 1:n, j = 1:n])
    function W(entries...)
        A = copy(prototype)
        fill!(nonzeros(A), 0.0)
        for (i, j, x) in (((i, i, 4.0) for i = 1:n)..., entries...)
            A[i, j] = x
        end
        return A
    end
    diagonal = [(i, i) for i = 1:n]
    first_union = vcat(diagonal, [(3, 1), (2, 3), (6, 4)])
    second_union = vcat(first_union, [(1, 3), (5, 4)])
    third_union = vcat(second_union, [(4, 6)])
    sequence = (
        (W((3, 1, -1.0), (2, 3, 0.5), (6, 4, -2.0)), 1, first_union),
        (
            W((3, 1, -1.5), (2, 3, 0.25), (6, 4, -2.0), (1, 3, 1.0), (5, 4, -0.5)),
            2,
            second_union,
        ),
        (W((3, 1, 2.0), (1, 3, -1.0), (5, 4, 0.75)), 2, second_union),
        (W((3, 1, 2.0), (2, 3, 1.0), (4, 6, -1.0)), 3, third_union),
    )
    b = collect(1.0:n)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), alg)
    c = cache.cacheval
    for (A, growths, counted) in sequence
        @test A.colptr == prototype.colptr && rowvals(A) == rowvals(prototype)
        cache.A = A
        @test _solves(LinearSolve.solve!(cache).u, A, b)
        @test c.growths == growths
        # The union rebuilt from the mask alone: the prototype's entries the mask
        # keeps, column by column in the prototype's order, with W's values.
        mask = c.in_union
        @test findall(mask) == sort!([_place(prototype, i, j) for (i, j) in counted])
        @test size(c.union) == size(prototype)
        @test c.union.colptr ==
              [1 + count(view(mask, 1:(prototype.colptr[j]-1))) for j = 1:(n+1)]
        @test rowvals(c.union) == rowvals(prototype)[mask]
        @test isequal(nonzeros(c.union), _over(prototype, A)[mask])
    end
end

# The bytes of the arrays a field holds: a sparse matrix's three, a bit vector's
# chunks, a vector's elements; a number holds none.
_array_bytes(x::SparseMatrixCSC) = sizeof(x.colptr) + sizeof(x.rowval) + sizeof(x.nzval)
_array_bytes(x::BitVector) = sizeof(x.chunks)
_array_bytes(x::Vector) = sizeof(x)
_array_bytes(::Number) = 0

# What the cache of a structured solver holds beside the union's matrix and the
# factorization's own state, summed over every other field of its type.
_filter_bytes(c) =
    sum(_array_bytes(getfield(c, f)) for f in fieldnames(typeof(c)) if f ∉ (:union, :inner))

@testset "the union filter keeps no map of the prototype's entries: $(alg)" for alg in
                                                                                _STRUCTURED

    # Beside the union and the factorization, the cache of a prototype of `N` entries
    # in `n` columns holds the prototype, 16 bytes an entry and a column pointer, a
    # bit an entry, and at most two integers a column: the ordering and the places
    # of the diagonal.
    n = 40
    prototype = sparse([abs(i - j) <= 3 ? 1.0 : 0.0 for i = 1:n, j = 1:n])
    N = nnz(prototype)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), ones(n)), alg)
    c = cache.cacheval
    @test isempty(c.tolerance)
    @test _filter_bytes(c) <= 16N + 8cld(N, 64) + 24(n + 1)
    # The values of a W on part of the prototype are spread over the prototype's own
    # stored values.
    part = sparse(vcat(1:n, 2:n), vcat(1:n, 1:(n-1)), vcat(fill(4.0, n), fill(-1.0, n - 1)))
    @test nnz(part) < N
    @test Integration._prototype_values!(c, part, alg) === nonzeros(c.prototype)
    @test isequal(nonzeros(c.prototype), _over(prototype, part))
end

@testset "the structured solvers refuse a singular W, a right-hand side that is not finite and an entry outside the prototype: $(alg)" for alg in
                                                                                                                                           _STRUCTURED

    n = 6
    W(diagonal, lower, upper) = sparse(
        vcat(1:n, 2:n, 1:(n-1)),
        vcat(1:n, 1:(n-1), 2:n),
        vcat(diagonal, lower, upper),
        n,
        n,
    )
    prototype = W(ones(n), ones(n - 1), ones(n - 1))
    b = collect(1.0:n)
    regular = W(fill(4.0, n), fill(-1.0, n - 1), fill(-1.0, n - 1))
    # The last two rows equal: singular, and their elimination is exact.
    singular = W(
        vcat(fill(4.0, n - 2), 1.0, 1.0),
        vcat(fill(-1.0, n - 3), 0.0, 1.0),
        vcat(fill(-1.0, n - 2), 1.0),
    )
    @test LinearAlgebra.rank(Matrix(singular)) == n - 1
    # The last column zero, its diagonal stored: a zero pivot no ordering avoids.
    zero_column =
        W(vcat(fill(4.0, n - 1), 0.0), fill(-1.0, n - 1), vcat(fill(-1.0, n - 2), 0.0))
    @test iszero(Matrix(zero_column)[:, n])
    # A regular W holding a NaN, which counts into the union and factors with
    # no singular status; and one whose last pivot, 1e-300, overflows the
    # solution of a right-hand side of 1e10.
    holding_nan = copy(regular)
    holding_nan[3, 4] = NaN
    overflowing = W(vcat(fill(4.0, n - 1), 1e-300), fill(-1.0, n - 1), fill(-1.0, n - 1))
    overflowing[n, n-1] = 0.0
    large = vcat(b[1:(n-1)], 1e10)
    for fresh in (true, false),
        (A, rhs) in
        ((singular, b), (zero_column, b), (holding_nan, b), (overflowing, large))

        cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), alg)
        if !fresh
            cache.A = regular
            @test _solves(LinearSolve.solve!(cache).u, regular, b)
        end
        cache.A = A
        cache.b = rhs
        sol = LinearSolve.solve!(cache)
        @test sol.retcode === OrdinaryDiffEq.ReturnCode.Infeasible
        @test all(isnan, sol.u)
        # A regular W after it is solved again.
        cache.A = regular
        cache.b = b
        @test _solves(LinearSolve.solve!(cache).u, regular, b)
    end
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), alg)
    cache.A = regular
    cache.b = vcat(b[1:(n-1)], NaN)
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Infeasible
    @test all(isnan, sol.u)
    cache.b = b
    @test _solves(LinearSolve.solve!(cache).u, regular, b)
    cache.A = sparse([1, n], [n, 1], [1.0, 1.0], n, n) + regular
    @test_throws ErrorException(
        "$(nameof(typeof(alg))): W has an entry outside the Jacobian's prototype",
    ) LinearSolve.solve!(cache)
end

@testset "the structured solvers factor a first W within the diagonal union: $(alg)" for alg in
                                                                                         _STRUCTURED

    n = 6
    prototype = sparse(vcat(1:n, 2:n, 1:(n-1)), vcat(1:n, 1:(n-1), 2:n), ones(3n - 2), n, n)
    b = collect(1.0:n)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), alg)
    diagonal = sparse(1:n, 1:n, collect(2.0:(n+1)), n, n)
    cache.A = diagonal
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
    @test _solves(sol.u, diagonal, b)
    c = cache.cacheval
    @test c.growths == 0
    @test nnz(c.union) == n
    # UMFPACK analyses the union inside its first numerical factorization.
    alg isa StructuredUMFPACK && @test c.inner.factor.symbolic.p != C_NULL
end

@testset "the structured UMFPACK frees the factors it supersedes" begin
    n = 6
    W(lower, upper) = sparse(
        vcat(1:n, 2:n, 1:(n-1)),
        vcat(1:n, 1:(n-1), 2:n),
        vcat(fill(4.0, n), lower, upper),
        n,
        n,
    )
    prototype = W(ones(n - 1), ones(n - 1))
    b = collect(1.0:n)
    cache =
        LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), StructuredUMFPACK())
    c = cache.cacheval
    cache.A = W(fill(-1.0, n - 1), zeros(n - 1))
    LinearSolve.solve!(cache)
    factor = c.inner.factor
    symbolic, numeric = factor.symbolic, factor.numeric
    @test symbolic.p != C_NULL && numeric.p != C_NULL
    # A W within the union: the same analysis, the numeric factors replaced.
    cache.A = W(fill(-2.0, n - 1), zeros(n - 1))
    @test _solves(LinearSolve.solve!(cache).u, cache.A, b)
    @test c.inner.factor === factor && factor.symbolic === symbolic
    @test numeric.p == C_NULL && factor.numeric.p != C_NULL
    # A growth: another factor object, the one before it freed.
    numeric = factor.numeric
    cache.A = W(fill(-1.0, n - 1), fill(-1.0, n - 1))
    @test _solves(LinearSolve.solve!(cache).u, cache.A, b)
    @test c.growths == 2
    @test c.inner.factor !== factor
    @test symbolic.p == C_NULL && numeric.p == C_NULL
end

@testset "the structured UMFPACK analyses every union under the symmetric strategy with AMD" begin
    # A cycle: the diagonal, the subdiagonal and the corner (1, n), so that no row
    # or column is a singleton and no off-diagonal entry has its transpose. On
    # such a pattern UMFPACK left to choose takes its unsymmetric strategy.
    n = 8
    cycle(d, l, corner) =
        sparse(vcat(1:n, 2:n, 1), vcat(1:n, 1:(n-1), n), vcat(d, l, corner), n, n)
    prototype = cycle(ones(n), ones(n - 1), 1.0)
    b = collect(1.0:n)
    LSS = SparseArrays.LibSuiteSparse
    used(F) = (F.info[LSS.UMFPACK_STRATEGY_USED+1], F.info[LSS.UMFPACK_ORDERING_USED+1])
    symmetric_amd =
        (Float64(LSS.UMFPACK_STRATEGY_SYMMETRIC), Float64(LSS.UMFPACK_ORDERING_AMD))
    cache =
        LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), StructuredUMFPACK())
    c = cache.cacheval
    first_W = cycle(fill(4.0, n), fill(-1.0, n - 1), -1.0)
    cache.A = first_W
    @test _solves(LinearSolve.solve!(cache).u, first_W, b)
    @test c.growths == 1
    @test nnz(c.union) == 2n
    @test used(c.inner.factor) == symmetric_amd
    # A W within the union: factored on the kept analysis.
    second_W = cycle(fill(3.0, n), fill(-2.0, n - 1), -0.5)
    cache.A = second_W
    @test _solves(LinearSolve.solve!(cache).u, second_W, b)
    @test c.growths == 1
    @test used(c.inner.factor) == symmetric_amd
    # UMFPACK's own choice on the union.
    @test first(used(LinearAlgebra.lu(copy(c.union); check = false))) ==
          LSS.UMFPACK_STRATEGY_UNSYMMETRIC
end

@testset "a factorization runs on one BLAS thread and restores the count it found" begin
    guarded(f) = Integration._on_one_blas_thread(f)
    found = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(3)
        # Nested entries see one thread; the count found is back once the
        # outermost leaves.
        seen = Int[]
        guarded() do
            push!(seen, BLAS.get_num_threads())
            guarded(() -> push!(seen, BLAS.get_num_threads()))
            push!(seen, BLAS.get_num_threads())
        end
        @test seen == [1, 1, 1]
        @test BLAS.get_num_threads() == 3
        # Also when what runs inside throws, at either depth.
        @test_throws ErrorException guarded(() -> error("inside"))
        @test BLAS.get_num_threads() == 3
        empty!(seen)
        guarded() do
            @test_throws ErrorException guarded(() -> error("inside"))
            push!(seen, BLAS.get_num_threads())
        end
        @test seen == [1]
        @test BLAS.get_num_threads() == 3
        # At one thread it sets nothing: a count set inside it stands.
        BLAS.set_num_threads(1)
        guarded(() -> BLAS.set_num_threads(2))
        @test BLAS.get_num_threads() == 2
    finally
        BLAS.set_num_threads(found)
    end
end

# A lattice of `nx × ny` cells of `c` unknowns, each cell coupled to itself and to
# its face neighbours by full blocks, as the Jacobian of a mesh of two dimensions
# at reach 1; its values from a fixed formula shifted by `phase`, its diagonal a
# tenth of its row's absolute sum, plus one. UMFPACK's fronts on it are wide
# enough for BLAS to run on several threads, and with a diagonal that does not
# dominate, a last bit of the factors reaches the solution.
function _block_lattice(nx, ny, c; phase = 0.0)
    rows, cols, values = Int[], Int[], Float64[]
    for j = 1:ny, i = 1:nx, (di, dj) in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
        (1 <= i + di <= nx && 1 <= j + dj <= ny) || continue
        p, q = i + (j - 1) * nx, i + di + (j + dj - 1) * nx
        for a = 1:c, e = 1:c
            r, s = (p - 1) * c + a, (q - 1) * c + e
            push!(rows, r)
            push!(cols, s)
            push!(values, r == s ? 0.0 : sin(0.7r + 1.3s + phase))
        end
    end
    A = sparse(rows, cols, values)
    return A + LinearAlgebra.Diagonal(0.1 .* vec(sum(abs, A; dims = 2)) .+ 1.0)
end

@testset "the structured UMFPACK repeats its bits at any BLAS thread count" begin
    first_W = _block_lattice(10, 6, 15)
    second_W = _block_lattice(10, 6, 15; phase = 1.0)
    prototype = copy(first_W)
    fill!(nonzeros(prototype), 1.0)
    b = sin.(1.0:size(prototype, 1))
    # A growth, then a W within the union: an analysis with its factorization,
    # then a factorization on that analysis.
    function solved()
        problem = LinearSolve.LinearProblem(copy(prototype), b)
        cache = LinearSolve.init(problem, StructuredUMFPACK())
        cache.A = first_W
        u1 = copy(LinearSolve.solve!(cache).u)
        cache.A = second_W
        u2 = copy(LinearSolve.solve!(cache).u)
        return u1, u2, cache.cacheval.growths
    end
    found = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        one = solved()
        BLAS.set_num_threads(4)
        four = solved()
        @test BLAS.get_num_threads() == 4
        @test one[3] == four[3] == 1
        @test LinearAlgebra.norm(first_W * one[1] - b) <= 1e-12 * LinearAlgebra.norm(b)
        @test LinearAlgebra.norm(second_W * one[2] - b) <= 1e-12 * LinearAlgebra.norm(b)
        @test isequal(four[1], one[1])
        @test isequal(four[2], one[2])
    finally
        BLAS.set_num_threads(found)
    end
end

# The topology of a problem's mesh and the layout of its state, as `setup` builds them.
function _topology_and_layout(problem; options...)
    def = setup(problem; options...).def
    return def.setup.topology, def.layout
end

@testset "a policy that names no linear solver takes the default of the mesh and of its state" begin
    line = _topology_and_layout(_slab(6))
    section = _topology_and_layout(_section(4, 3))
    slab = _topology_and_layout(_charring_slab(6, 5); use_ale = true, closure = :column)
    @test default_linear_solver(first(line)) isa StructuredKLU
    @test default_linear_solver(first(section)) isa StructuredUMFPACK
    # A mesh of more dimensions splits its solve where it moves and its state holds
    # the closure's multipliers; a line's holds node velocities, and so does that of
    # a mesh whose velocity is prescribed.
    @test default_linear_solver(line...) isa StructuredKLU
    @test default_linear_solver(_topology_and_layout(_slab(6); use_ale = true)...) isa
          StructuredKLU
    @test default_linear_solver(section...) isa StructuredUMFPACK
    prescribed = _topology_and_layout(
        _inert_section(4, 3);
        use_ale = true,
        correction = PrescribedCorrection((x, t) -> -1e-4 * x),
    )
    @test is_moving(last(prescribed))
    @test default_linear_solver(prescribed...) isa StructuredUMFPACK
    @test default_linear_solver(slab...) === SplitUMFPACK(shared = true)
    between_walls = _topology_and_layout(
        _charring_slab(6, 5);
        use_ale = true,
        closure = :potential,
        slip = (:left => 1, :right => 1),
    )
    @test default_linear_solver(between_walls...) === SplitUMFPACK(shared = true)
    for mesh in (
        box_mesh(_nodes(4, 0.02), _nodes(4, 0.01); coordinates = Cylindrical()),
        box_mesh(_nodes(2, 0.02), _nodes(2, 0.02), _nodes(3, 0.01)),
    )
        moving = _topology_and_layout(_charring(mesh); use_ale = true, closure = :column)
        @test default_linear_solver(moving...) === SplitUMFPACK(shared = true)
    end
    for policy in (default_policy, rodas5p_policy, fbdf_policy, kencarp4_policy)
        # On a line, the policy that names the structured KLU, in type and in
        # every field.
        named = policy(StructuredKLU())
        resolved = Integration._resolved(policy(), line...)
        @test resolved === named
        @test Integration._resolved(policy(), section...).alg.linsolve isa StructuredUMFPACK
        @test Integration._resolved(policy(), slab...).alg.linsolve ===
              SplitUMFPACK(shared = true)
        # A policy that names its solver keeps it on every mesh.
        for linsolve in (
            StructuredKLU(),
            StructuredUMFPACK(),
            SplitUMFPACK(),
            KLUFactorization(),
            UMFPACKFactorization(),
        )
            given = policy(linsolve)
            @test Integration._resolved(given, line...) === given
            @test Integration._resolved(given, section...) === given
            @test Integration._resolved(given, slab...) === given
        end
    end
    # On a line, the methods the policies build with the structured KLU named.
    auto = OrdinaryDiffEq.AutoFiniteDiff()
    for (policy, alg) in (
        (rodas5p_policy, Integration.Rodas5P(autodiff = auto, linsolve = StructuredKLU())),
        (
            kencarp4_policy,
            KenCarp4(autodiff = auto, linsolve = StructuredKLU(), smooth_est = false),
        ),
        (
            fbdf_policy,
            Integration.FBDF(
                autodiff = auto,
                linsolve = StructuredKLU(),
                nlsolve = Integration.NLNewton(κ = 1 // 10000),
            ),
        ),
    )
        resolved = Integration._resolved(policy(), line...).alg
        @test resolved === alg
    end
    # A method that solves no linear system passes through.
    explicit = IntegratorPolicy(OrdinaryDiffEq.Tsit5(), :solver_chosen, :keep, 1e-6)
    @test Integration._resolved(explicit, line...) === explicit
    @test Integration._resolved(explicit, slab...) === explicit
    # A line's integrator is the one its solver named builds: the type each solve's
    # integrator has at every accepted step.
    problem = _slab(6)
    seen = map((default_policy(), default_policy(StructuredKLU()))) do integrator_policy
        types = Type[]
        probe = DiscreteCallback(
            (u, t, integrator) -> true,
            integrator -> push!(types, typeof(integrator));
            save_positions = (false, false),
        )
        sol = Integration.solve(
            problem;
            integrator_policy,
            callback = probe,
            saveat = Float64[],
        )
        @test sol.retcode === :Success
        @test !isempty(types) && allequal(types)
        return first(types)
    end
    @test seen[1] === seen[2]
    # Outside `solve` the method of a policy built without a solver holds the
    # placeholder, which LinearSolve does not know; named, the solver is used.
    f!(du, u, p, t) = (du .= -u)
    jac!(J, u, p, t) = (J .= -sparse(1.0LinearAlgebra.I, 3, 3))
    direct = ODEProblem(
        OrdinaryDiffEq.ODEFunction(
            f!;
            jac = jac!,
            jac_prototype = sparse(1.0LinearAlgebra.I, 3, 3),
        ),
        ones(3),
        (0.0, 1.0),
    )
    @test_throws MethodError OrdinaryDiffEq.solve(direct, rodas5p_policy().alg)
    by_name = OrdinaryDiffEq.solve(direct, rodas5p_policy(StructuredKLU()).alg)
    @test by_name.retcode == OrdinaryDiffEq.ReturnCode.Success
end

@testset "the structured KLU keeps one ordering as the union grows" begin
    n = 6
    rows = Int[]
    cols = Int[]
    for j = 1:n, i in (j - 1, j, j + 1)
        1 <= i <= n && (push!(rows, i); push!(cols, j))
    end
    prototype = sparse(rows, cols, ones(length(rows)), n, n)
    W(lower, upper) = sparse(
        vcat(1:n, 2:n, 1:(n-1)),
        vcat(1:n, 1:(n-1), 2:n),
        vcat(fill(4.0, n), lower, upper),
        n,
        n,
    )
    b = collect(1.0:n)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), StructuredKLU())
    c = cache.cacheval
    order = copy(c.order)
    @test sort(order) == 0:(n-1)
    # Lower triangular, then upper, then both: each grows the union and takes its
    # own block triangular form on the same ordering.
    for (lower, upper, growths, blocks) in (
        (fill(-1.0, n - 1), zeros(n - 1), 1, n),
        (fill(-1.0, n - 1), vcat(-1.0, zeros(n - 2)), 2, n - 1),
        (fill(-1.0, n - 1), fill(-1.0, n - 1), 3, 1),
    )
        A = W(lower, upper)
        cache.A = A
        @test LinearSolve.solve!(cache).u ≈ Matrix(A) \ b
        @test c.growths == growths
        @test c.order == order
        @test c.inner.cacheval.symbolic.ordering == 2
        @test c.inner.cacheval.symbolic.nblocks == blocks
    end
    # A zero on the diagonal takes its pivot from a block of two.
    A = W(fill(-1.0, n - 1), fill(-1.0, n - 1))
    A[1, 1] = 0.0
    cache.A = A
    @test LinearSolve.solve!(cache).u ≈ Matrix(A) \ b
end

@testset "the structured KLU leaves out entries negligible to the solve" begin
    n = 6
    rows = Int[]
    cols = Int[]
    for j = 1:n, i in (j - 1, j, j + 1)
        1 <= i <= n && (push!(rows, i); push!(cols, j))
    end
    prototype = sparse(rows, cols, ones(length(rows)), n, n)
    # One entry w₂₁ on a diagonal of 4; the others of the prototype are stored zeros.
    W(entry; diagonal = fill(4.0, n)) = sparse(
        vcat(1:n, 2:n, 1:(n-1)),
        vcat(1:n, 1:(n-1), 2:n),
        vcat(diagonal, entry, zeros(n - 2), zeros(n - 1)),
        n,
        n,
    )
    b = collect(1.0:n)
    bar = eps() * 4.0
    fresh() =
        LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), StructuredKLU())
    grown(cache, A) = (cache.A = A; LinearSolve.solve!(cache); cache.cacheval)

    # Unbound, every nonzero counts, however small.
    c = grown(fresh(), W(1e-3bar))
    @test c.growths == 1
    @test nnz(c.union) == n + 1

    # Bound, an entry under the bar stays out and one over it grows the union.
    cache = fresh()
    c = cache.cacheval
    c.tolerance = ones(n)
    grown(cache, W(0.5bar))
    @test c.growths == 0
    @test nnz(c.union) == n
    grown(cache, W(2bar))
    @test c.growths == 1
    @test nnz(c.union) == n + 1

    # The test depends on neither the row's scale nor the unknowns' units: a row
    # taken by `r` and an unknown taken by `s`, tolerance with it, change nothing.
    for r in (1e-12, 1.0, 1e12),
        s in (1e-12, 1.0, 1e12),
        (entry, growths) in ((0.5bar, 0), (2bar, 1))

        cache = fresh()
        c = cache.cacheval
        c.tolerance = ones(n)
        c.tolerance[1] = s
        d = fill(4.0, n)
        d[1] *= 1 / s
        d[2] *= r
        grown(cache, W(entry * r / s; diagonal = d))
        @test c.growths == growths
    end

    # A growth takes in what stands above the lower bar, and nothing under it.
    cache = fresh()
    c = cache.cacheval
    c.tolerance = ones(n)
    A = W(2bar)
    A[3, 2] = 0.5bar
    A[4, 3] = 1e-4bar
    grown(cache, A)
    @test c.growths == 1
    @test nnz(c.union) == n + 2
    @test LinearSolve.solve!(cache).u ≈ Matrix(A) \ b

    # The lower bar reads the tolerance of the entry's column, as the bar does: with
    # unknown 2 taken by `s`, its tolerance and its column with it, a growth takes in
    # an entry of row 3 that stands between the two bars and leaves out one under
    # the lower bar, whatever `s`. The union is then the diagonal, the entry w₂₁
    # that grew it and the entry taken in.
    for s in (1e-12, 1.0, 1e12), (entry, taken) in ((0.5bar, 1), (1e-4bar, 0))
        cache = fresh()
        c = cache.cacheval
        c.tolerance = ones(n)
        c.tolerance[2] = s
        d = fill(4.0, n)
        d[2] /= s
        A = W(2bar; diagonal = d)
        A[3, 2] = entry / s
        grown(cache, A)
        @test c.growths == 1
        @test nnz(c.union) == n + 1 + taken
    end

    # A zero diagonal gives no bar, and a NaN does not pass one.
    cache = fresh()
    c = cache.cacheval
    c.tolerance = ones(n)
    d = fill(4.0, n)
    d[2] = 0.0
    grown(cache, W(1e-30; diagonal = d))
    @test c.growths == 1
    cache = fresh()
    c = cache.cacheval
    c.tolerance = ones(n)
    grown(cache, W(NaN))
    @test c.growths == 1

    # A tolerance that is not positive gives no scale, so it is not bound.
    cache = fresh()
    c = cache.cacheval
    binder = (; cache = (; linsolve = cache))
    Integration.bind_tolerances!(binder, zeros(n))
    @test isempty(c.tolerance)
    Integration.bind_tolerances!(binder, ones(n))
    @test c.tolerance == ones(n)
end

# A callback that keeps the structured cache of the integrator's linear solve, with the
# integrator's tolerances, in `held` at every accepted step.
_keeping_cache(held) = DiscreteCallback(
    (u, t, integrator) -> true,
    integrator -> begin
        held[] = (Integration._structured_cache(integrator.cache), integrator.opts.abstol)
    end;
    save_positions = (false, false),
)

@testset "a solve binds its tolerances to the structured solvers: $(name)" for (
    name,
    problem,
    kind,
    options,
) in (
    ("a line", _slab(6), Integration.StructuredCache{<:LinearSolve.LinearCache}, (;)),
    (
        "a section",
        _section(4, 3),
        Integration.StructuredCache{Integration.UMFPACKState},
        (;),
    ),
    (
        "a moving slab",
        _charring_slab(6, 5),
        Integration.StructuredCache{Integration.SplitState},
        (; use_ale = true, closure = :column),
    ),
)
    for policy in (default_policy(), fbdf_policy(), kencarp4_policy())
        bound = Ref{Any}(nothing)
        sol = Integration.solve(
            problem;
            integrator_policy = policy,
            callback = _keeping_cache(bound),
            options...,
        )
        @test sol.retcode === :Success
        c, abstol = bound[]
        @test c isa kind
        @test c.tolerance === abstol
        # On the section the reactions of its cold cells are negligible to the
        # solve: their entries stay out of the union.
        name == "a section" && @test count(c.in_union) == nnz(c.union) < nnz(c.prototype)
        # On the moving slab the split solve holds the mesh's unknowns: both
        # coordinates of every node and the multiplier of every cell.
        if name == "a moving slab"
            layout = setup(problem; options...).def.layout
            @test c.inner.mesh == Integration._mesh_unknowns(layout)
            @test count(c.inner.mesh) ==
                  2 * n_nodes(layout) + n_cells(layout) ==
                  2 * 42 + 30
            @test c.inner.moving == findall(c.inner.mesh)
            @test c.inner.physics == findall(!, c.inner.mesh)
        end
    end
    # Any other linear solver has no cache to bind.
    @test Integration._structured_cache((; linsolve = (; cacheval = nothing))) === nothing
    @test Integration._structured_cache((;)) === nothing
end

@testset "a direct solve gives the split solve no unknown of a mesh and takes two products a solve" begin
    # Diffusion on a line, as a plain `OrdinaryDiffEq` problem. Nothing is bound, so the
    # physics block is the whole union: its factors' solution is within the iteration's
    # tolerance at the first product, and the check takes the second.
    n = 5
    A = sparse([i == j ? -2.0 : abs(i - j) == 1 ? 1.0 : 0.0 for i = 1:n, j = 1:n])
    f = OrdinaryDiffEq.ODEFunction(
        (du, u, p, t) -> LinearAlgebra.mul!(du, A, u);
        jac = (J, u, p, t) -> copyto!(nonzeros(J), nonzeros(A)),
        jac_prototype = copy(A),
    )
    held = Ref{Any}(nothing)
    sol = OrdinaryDiffEq.solve(
        ODEProblem(f, collect(1.0:n), (0.0, 1.0)),
        rodas5p_policy(SplitUMFPACK()).alg;
        callback = _keeping_cache(held),
        reltol = 1e-8,
        abstol = 1e-10,
    )
    @test sol.retcode == OrdinaryDiffEq.ReturnCode.Success
    @test sol.u[end] ≈ exp(Matrix(A)) * (1.0:n) rtol = 1e-6
    c = first(held[])
    @test c isa Integration.StructuredCache{Integration.SplitState}
    @test isempty(c.tolerance)
    @test !any(c.inner.mesh) && isempty(c.inner.moving)
    @test c.inner.wholes == 0
    @test c.inner.products == 2 * sol.stats.nsolve > 0
end

# Every snapshot's temperatures, in order.
_snapshot_T(sol) =
    reduce(vcat, (snapshot(sol, k).T for k in eachindex(snapshot_times(sol))))

@testset "each structured solver solves the other kind of mesh where it is named: $(name)" for (
    name,
    problem,
    named,
    default_kind,
) in (
    ("a section under KLU", _inert_section(4, 3), StructuredKLU(), StructuredUMFPACK),
    ("a line under UMFPACK", _slab(6), StructuredUMFPACK(), StructuredKLU),
    (
        "a fixed section under the split",
        _inert_section(4, 3),
        SplitUMFPACK(),
        StructuredUMFPACK,
    ),
    ("a line under the split", _slab(6), SplitUMFPACK(), StructuredKLU),
)
    # The error norm is the states' RMS here: two solves by direct solvers take the
    # same steps, and their fields differ by the linear solves' round-off, well within
    # the tolerance. The split's iteration stops at a tolerance of its own, so its
    # step counts are held within the larger of 20 and 3 %.
    options = (; abstol = 1e-8, reltol = 1e-6)
    splits = named isa SplitUMFPACK
    held = Ref{Any}(nothing)
    by_default =
        Integration.solve(problem; integrator_policy = default_policy(), options...)
    by_name = Integration.solve(
        problem;
        integrator_policy = default_policy(named),
        callback = splits ? _keeping_cache(held) : nothing,
        options...,
    )
    @test by_default.retcode === by_name.retcode === :Success
    @test by_default.raw_solution.alg.linsolve isa default_kind
    @test by_name.raw_solution.alg.linsolve isa typeof(named)
    counts, expected = by_name.statistics, by_default.statistics
    if splits
        near(a, b) = abs(a - b) <= max(20, 0.03b)
        @test near(counts.accepted, expected.accepted)
        @test near(counts.rejected, expected.rejected)
        # A mesh at rest has no unknown of its own: the physics block is the whole
        # union, whose factors' solution is within the iteration's tolerance at the
        # first product, and every solve takes that product and the check's.
        @test counts.whole_factorizations == 0
        @test counts.linear_products == 2 * counts.linear_solves > 0
        @test counts.linear_products <=
              (Integration.SPLIT_PRODUCTS + 1) * counts.linear_solves
        c = first(held[])
        @test c isa Integration.StructuredCache{Integration.SplitState}
        @test !any(c.inner.mesh) && isempty(c.inner.moving)
    else
        @test counts.accepted == expected.accepted
        @test counts.rejected == expected.rejected
    end
    @test snapshot_times(by_name) == snapshot_times(by_default)
    T, T_named = _snapshot_T(by_default), _snapshot_T(by_name)
    @test all(abs.(T_named .- T) .<= options.abstol .+ options.reltol .* abs.(T))
end

# The structured UMFPACK with the back-solves made to fail whose number `fails`
# holds of: what the integrator sees of a linear solve that fails, a solution of NaN
# with an infeasible return code. Its calls and the failed ones are counted.
struct _FailingSolve <: LinearSolve.AbstractSparseFactorization
    fails::Function
    calls::Base.RefValue{Int}
    failed::Base.RefValue{Int}
end
_FailingSolve(fails = Returns(false)) = _FailingSolve(fails, Ref(0), Ref(0))
LinearSolve.init_cacheval(
    ::_FailingSolve,
    A::SparseMatrixCSC{Float64,Int},
    b,
    u,
    Pl,
    Pr,
    maxiters::Int,
    abstol,
    reltol,
    verbose::Union{Bool,LinearSolve.LinearVerbosity},
    assumptions::LinearSolve.OperatorAssumptions,
) = LinearSolve.init_cacheval(
    StructuredUMFPACK(),
    A,
    b,
    u,
    Pl,
    Pr,
    maxiters,
    abstol,
    reltol,
    verbose,
    assumptions,
)
function OrdinaryDiffEq.SciMLBase.solve!(
    cache::LinearSolve.LinearCache,
    alg::_FailingSolve;
    kwargs...,
)
    sol = OrdinaryDiffEq.SciMLBase.solve!(cache, StructuredUMFPACK(); kwargs...)
    alg.calls[] += 1
    alg.fails(alg.calls[]) || return sol
    alg.failed[] += 1
    fill!(cache.u, NaN)
    return OrdinaryDiffEq.SciMLBase.build_linear_solution(
        alg,
        cache.u,
        nothing,
        cache;
        retcode = OrdinaryDiffEq.ReturnCode.Infeasible,
    )
end

# The steps of `rejected` beside those the error and domain tests refused, which the
# integrator counts itself: the ones refused by a linear solve that failed.
_refused(sol) = sol.statistics.rejected - sol.raw_solution.stats.nreject

# Whether the counters part the steps that `failed` back-solves refused as they must.
# Rodas5P refuses a step at its first back-solve that fails, and each is one of
# `rejected`. Under KenCarp4 and FBDF the Newton iteration fails with the back-solve,
# starts again on a fresh Jacobian or refuses the step, and such a step is one of
# `nonlinear_failures` and none of `rejected`.
function _parts_the_steps(sol, failed, policy_name)
    policy_name == "Rodas5P" || return _refused(sol) == 0
    return _refused(sol) == failed && sol.statistics.nonlinear_failures == 0
end

@testset "a back-solve that is not finite is rejected and never returned: $(name), $(policy_name)" for (
        name,
        problem,
    ) in (
        ("a section with Darcy gas", _section(4, 3; κ = 1e-12)),
        ("an inert section", _inert_section(4, 3)),
    ),
    (policy_name, policy) in
    (("Rodas5P", default_policy), ("KenCarp4", kencarp4_policy), ("FBDF", fbdf_policy))

    options = (; abstol = 1e-8, reltol = 1e-6, saveat = Float64[])
    counted = _FailingSolve()
    clean = Integration.solve(problem; integrator_policy = policy(counted), options...)
    @test clean.retcode === :Success
    @test _parts_the_steps(clean, 0, policy_name)
    at = counted.calls[] ÷ 2
    # One back-solve fails midway: the step is rejected and the solve recovers.
    once = _FailingSolve(==(at))
    recovered = Integration.solve(problem; integrator_policy = policy(once), options...)
    @test once.calls[] > at
    @test once.failed[] == 1
    @test recovered.retcode === :Success
    @test _parts_the_steps(recovered, 1, policy_name)
    T, T_clean =
        snapshot(recovered, length(recovered.t)).T, snapshot(clean, length(clean.t)).T
    @test maximum(abs, T .- T_clean) <= 1e-5 * maximum(abs, T_clean)
    # Every back-solve fails from midway: the solve stops short, with no state
    # that is not finite.
    from = _FailingSolve(>=(at))
    stopped = Integration.solve(problem; integrator_policy = policy(from), options...)
    @test from.calls[] > at
    @test stopped.retcode === :DtLessThanMin
    @test _parts_the_steps(stopped, from.failed[], policy_name)
    @test policy_name == "Rodas5P" || stopped.statistics.nonlinear_failures > 1
    @test stopped.t[end] < problem.tspan[2]
    @test all(u -> all(isfinite, u), stopped.raw_solution.u)
    @test all(k -> all(isfinite, snapshot(stopped, k).T), eachindex(stopped.t))
    @info "a back-solve that is not finite, $name, $policy_name: " *
          "the clean solve's back-solves $(counted.calls[]), the recovered " *
          "solve's last temperatures within $(maximum(abs, T .- T_clean) / maximum(abs, T_clean)) " *
          "of the clean ones; the stopped solve $(stopped.retcode) at $(stopped.t[end]) s"
end

@testset "a fixed step whose linear solve fails ends the solve at the state before it: $(policy_name)" for (
    policy_name,
    policy,
) in (
    ("Rodas5P", default_policy),
    ("KenCarp4", kencarp4_policy),
    ("FBDF", fbdf_policy),
)
    problem = _inert_section(4, 3)
    dt = problem.tspan[2] / 20
    saveat = range(0.0, problem.tspan[2]; length = 21)
    options = (; adaptive = false, dt, saveat)
    counted = _FailingSolve()
    clean = Integration.solve(problem; integrator_policy = policy(counted), options...)
    @test clean.retcode === :Success
    counts(sol) = map(
        count -> getfield(sol.statistics, count),
        (:accepted, :rejected, :nonlinear_failures),
    )
    @test counts(clean) == (20, 0, 0)
    from = _FailingSolve(>=(counted.calls[] ÷ 2))
    stopped = Integration.solve(problem; integrator_policy = policy(from), options...)
    @test stopped.retcode === :ConvergenceFailure
    accepted, rejected, nonlinear_failures = counts(stopped)
    @test 0 < accepted < 20
    @test (rejected, nonlinear_failures) == (policy_name == "Rodas5P" ? (1, 0) : (0, 1))
    @test stopped.t[end] ≈ accepted * dt
    @test snapshot(stopped, length(stopped.t)).T ≈ snapshot(clean, accepted + 1).T rtol =
        1e-12
end

@testset "a step a failed linear solve refused is counted once across the deactivations: $(policy_name)" for (
    policy_name,
    policy,
) in (
    ("Rodas5P", default_policy),
    ("KenCarp4", kencarp4_policy),
    ("FBDF", fbdf_policy),
)
    # The first two back-solves after every sixtieth accepted step from the twentieth on
    # fail: two attempts of Rodas5P; under a Newton method one attempt, where its iteration
    # starts again on a fresh Jacobian after the first, or two. The failures are three
    # times as far apart as the steps over which a Newton failure caps the step. The solves
    # an event takes for the interpolant of the step it cuts belong to no attempt, and none
    # fails.
    due, accepted, from = Ref(0), Ref(0), Float64[]
    failing = _FailingSolve(_ -> due[] > 0 && (due[] -= 1; true))
    sol = Integration.solve(
        _ablating(30);
        use_ale = false,
        deactivation = true,
        integrator_policy = policy(failing),
        callback = DiscreteCallback(
            (u, t, integrator) ->
                (accepted[] += 1) % 3FAILURE_MEMORY_STEPS == FAILURE_MEMORY_STEPS,
            integrator -> begin
                due[] = 2
                push!(from, integrator.t)
            end;
            save_positions = (false, false),
        ),
        saveat = Float64[],
    )
    @test sol.retcode === :Success
    @test failing.failed[] == 2length(from) - due[]
    # Attempts fail before, between and after the deactivations.
    first_event, last_event = first(sol.events).t, last(sol.events).t
    @test sol.statistics.invocations > 10
    @test minimum(from) < first_event
    @test any(t -> first_event < t < last_event, from)
    @test _parts_the_steps(sol, failing.failed[], policy_name)
    @test policy_name == "Rodas5P" ||
          length(from) - 1 <= sol.statistics.nonlinear_failures <= failing.failed[]
end

@testset "the lumped mass forms W in place on the Jacobian's structure" begin
    n = 5
    J = sparse(
        vcat(1:n, 2:n, 1:(n-1)),
        vcat(1:n, 1:(n-1), 2:n),
        vcat(fill(2.0, n), fill(-1.0, n - 1), fill(0.5, n - 1)),
        n,
        n,
    )
    J[2, 1] = 0.0
    d = [1.0, 0.0, 1.0, 1.0, 0.0]
    M = LinearAlgebra.Diagonal(Pyrolysis.States.LumpedMass(d, Int[]))
    @test M == LinearAlgebra.Diagonal(d)
    @test M * ones(n) == d
    W = copy(J)
    fill!(nonzeros(W), 1.0)
    form! = Integration.OrdinaryDiffEqDifferentiation.jacobian2W!
    form!(W, M, 0.25, J)
    @test M.diag.shifted == [J.colptr[j] + (j > 1) for j in findall(!iszero, d)]
    @test W.colptr == J.colptr && W.rowval == J.rowval
    @test W == J - LinearAlgebra.Diagonal(d) / 0.25
    allocated(W, M, J) = @allocated form!(W, M, 0.5, J)
    allocated(W, M, J)
    @test allocated(W, M, J) == 0
    # A mass other than one scales its row's shift.
    scaled = [2.0, 0.0, 0.5, 1.0, 0.0]
    form!(W, LinearAlgebra.Diagonal(Pyrolysis.States.LumpedMass(scaled, Int[])), 0.25, J)
    @test W == J - LinearAlgebra.Diagonal(scaled) / 0.25
end

@testset "the structured solvers take a W on part of the prototype: $(alg)" for alg in
                                                                                _STRUCTURED

    n = 4
    b = collect(1.0:n)
    W = sparse([4.0 0.0 1.0 0.0; 0.0 3.0 0.0 0.0; 1.0 0.0 5.0 0.0; 0.0 2.0 0.0 6.0])
    prototype = sparse(ones(n, n))
    @test nnz(W) < nnz(prototype)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), alg)
    cache.A = W
    @test _solves(LinearSolve.solve!(cache).u, W, b)
    @test cache.cacheval.growths == 1
    # A second W on another part of the prototype, without the entry (3, 1) of the
    # first, which the union holds: its value there is zero, not the first's.
    second = sparse([4.0 0.0 1.0 0.0; 0.0 3.0 0.0 0.0; 0.0 0.0 5.0 2.0; 0.0 2.0 0.0 6.0])
    @test !iszero(W[3, 1]) && nnz(second) == nnz(W)
    cache.A = second
    @test _solves(LinearSolve.solve!(cache).u, second, b)
    @test cache.cacheval.growths == 2
    @test nnz(cache.cacheval.union) == nnz(W) + 1
    # An entry outside the prototype, or another size, is an error that names
    # the solver.
    name = nameof(typeof(alg))
    diagonal = sparse(1.0LinearAlgebra.I, n, n)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(diagonal), b), alg)
    cache.A = W
    @test_throws ErrorException("$name: W has an entry outside the Jacobian's prototype") LinearSolve.solve!(
        cache,
    )
    cache.A = sparse(1.0LinearAlgebra.I, n + 1, n + 1)
    @test_throws ErrorException("$name: W is not the size of the Jacobian's prototype") LinearSolve.solve!(
        cache,
    )
    # A plain diagonal mass matrix has no method of its own, so the integrator forms
    # W by a sparse broadcast, which drops the stored zeros of a full prototype.
    f!(du, u, p, t) = begin
        du[1] = -u[1]
        du[2] = u[1] - u[2]
        du[3] = u[1] + u[2] + u[3] - 1.0
        return nothing
    end
    jac!(J, u, p, t) = begin
        fill!(nonzeros(J), 0.0)
        J[1, 1] = -1.0
        J[2, 1] = 1.0
        J[2, 2] = -1.0
        J[3, 1] = 1.0
        J[3, 2] = 1.0
        J[3, 3] = 1.0
        return nothing
    end
    fun = OrdinaryDiffEq.ODEFunction(
        f!;
        mass_matrix = LinearAlgebra.Diagonal([1.0, 1.0, 0.0]),
        jac = jac!,
        jac_prototype = sparse(ones(3, 3)),
    )
    sol = OrdinaryDiffEq.solve(
        ODEProblem(fun, [1.0, 0.0, 0.0], (0.0, 1.0)),
        Integration.Rodas5P(autodiff = OrdinaryDiffEq.AutoFiniteDiff(), linsolve = alg);
        reltol = 1e-8,
        abstol = 1e-10,
    )
    @test sol.retcode == OrdinaryDiffEq.ReturnCode.Success
    @test sol.u[end] ≈ [exp(-1.0), exp(-1.0), 1.0 - 2.0exp(-1.0)] rtol = 1e-6
end

# A split solve's cache for matrices on the structure of `prototype`, bound to the
# per-row tolerances `τ` and to the unknowns of the mesh that `mesh` flags.
function _bound_split(prototype, b, τ, mesh; refuse = false)
    problem = LinearSolve.LinearProblem(copy(prototype), b)
    cache = LinearSolve.init(problem, SplitUMFPACK(; refuse))
    Integration.bind_tolerances!((; cache = (; linsolve = cache)), τ)
    Integration._bind!(cache.cacheval.inner, mesh)
    return cache
end

# The products and the whole factorizations a split solve's cache has counted.
_counted(cache) = (cache.cacheval.inner.products, cache.cacheval.inner.wholes)

# The split solve's scale of each row of `W`: one over the diagonal times the row's
# tolerance, one over the tolerance where the diagonal is zero.
_scales(W, τ) = [iszero(W[i, i]) ? inv(τ[i]) : inv(abs(W[i, i]) * τ[i]) for i in axes(W, 1)]

# The residual of `W u = b` in those scales, over the right-hand side's.
_own_residual(u, W, b, ρ) =
    LinearAlgebra.norm(ρ .* (W * u - b)) / LinearAlgebra.norm(ρ .* b)

# The least own residual within reach of each product of the split's iteration, up to
# the one that solves the system: the least squares over the Krylov spaces of `W`
# preconditioned by itself without the physics' rows on the mesh's columns, from a
# start of zero, in dense arithmetic.
function _least_residuals(W, mesh, ρ, b)
    A = ρ .* Matrix(W)
    M = copy(A)
    M[.!mesh, mesh] .= 0.0
    operator = A / M
    r = ρ .* b / LinearAlgebra.norm(ρ .* b)
    basis = zeros(length(b), 0)
    direction = r
    least = Float64[]
    while isempty(least) || last(least) > 1e-14
        basis = hcat(basis, direction)
        reached = operator * basis
        push!(least, LinearAlgebra.norm(r - reached * (reached \ r)))
        length(least) == length(b) && break
        direction = operator * direction
        for _ = 1:2
            direction -= basis * (basis' * direction)
        end
        direction /= LinearAlgebra.norm(direction)
    end
    return least
end

# A `W` of 12 physics and 6 mesh unknowns, every third unknown the mesh's, and their
# tolerances, which spread over nearly three decades. The physics block and the
# mesh block are tridiagonal, each dominated by its diagonal. Each row of the mesh
# holds two entries on the physics' columns, a tenth of its diagonal, and four rows
# of the physics hold one entry each on the mesh's columns, `coupling` times their
# diagonal. `phase` moves every value, and `grown` puts one more entry in each of
# the four blocks.
const _SPLIT_MESH = BitVector(i % 3 == 2 for i = 1:18)
const _SPLIT_TOLERANCES = [10.0^(-4 - (5i % 18) / 6) for i = 1:18]
function _split_matrix(; coupling = 0.1, phase = 0.0, grown = false)
    p, m = findall(!, _SPLIT_MESH), findall(_SPLIT_MESH)
    entries = Tuple{Int,Int,Float64}[]
    for (block, diagonal) in ((p, 4.0), (m, 6.0)), k in eachindex(block)
        push!(entries, (block[k], block[k], diagonal + sin(k + phase)))
        k == 1 && continue
        push!(entries, (block[k], block[k-1], -1.0 + 0.1sin(2k + phase)))
        push!(entries, (block[k-1], block[k], -1.0 + 0.1cos(3k + phase)))
    end
    for k in eachindex(m)
        push!(entries, (m[k], p[2k-1], 0.6 + 0.1sin(k + phase)))
        push!(entries, (m[k], p[2k], -0.6 + 0.1cos(k + phase)))
    end
    for (row, column) in ((2, 5), (5, 1), (8, 4), (11, 6))
        push!(entries, (p[row], m[column], coupling * (4.0 + sin(row + phase))))
    end
    if grown
        append!(entries, [(p[1], p[6], 0.5), (m[2], m[6], 0.5)])
        append!(entries, [(m[1], p[9], 0.5), (p[12], m[1], 0.05)])
    end
    return sparse(first.(entries), getindex.(entries, 2), last.(entries), 18, 18)
end

# A right-hand side whose rows are of one size in the split solve's scales.
_scaled_rhs(W, τ, phase = 0.0) = sin.((1:size(W, 1)) .+ phase) ./ _scales(W, τ)

@testset "the split solve factors the physics and the mesh apart, keeps the mesh's rows on the physics' columns and leaves the rest out" begin
    mesh, τ = _SPLIT_MESH, _SPLIT_TOLERANCES
    p, m = findall(!, mesh), findall(mesh)
    # The first W's analysis, a W factored on it, and a growth that puts an entry in
    # each block.
    sequence = (
        (_split_matrix(), 1),
        (_split_matrix(phase = 1.0), 1),
        (_split_matrix(phase = 2.0, grown = true), 2),
    )
    b = _scaled_rhs(first(first(sequence)), τ)
    cache = _bound_split(_split_matrix(grown = true), b, τ, mesh)
    s = cache.cacheval.inner
    @test s.physics == p && s.moving == m
    held(F) = SparseMatrixCSC(F.m, F.n, F.colptr .+ 1, F.rowval .+ 1, F.nzval)
    for (W, growths) in sequence
        cache.A = W
        @test LinearSolve.solve!(cache).retcode === OrdinaryDiffEq.ReturnCode.Success
        union = cache.cacheval.union
        @test cache.cacheval.growths == growths
        @test nnz(union) == nnz(W)
        for (block, rows, columns) in ((held(s.pp), p, p), (held(s.mm), m, m), (s.mp, m, p))
            sliced = union[rows, columns]
            @test block.colptr == sliced.colptr && rowvals(block) == rowvals(sliced)
            @test isequal(nonzeros(block), nonzeros(sliced))
        end
        # The four of the physics' rows on the mesh's columns, five after the growth,
        # are in no block.
        @test nnz(union) - nnz(held(s.pp)) - nnz(held(s.mm)) - nnz(s.mp) ==
              nnz(union[p, m]) ==
              3 + growths
        # The preconditioner is the block triangular solve.
        v = cos.(1.0:18)
        z = Integration._precondition!(similar(v), s, v)
        dense = Matrix(W)
        physics = dense[p, p] \ v[p]
        moving = dense[m, m] \ (v[m] - dense[m, p] * physics)
        @test LinearAlgebra.norm(z[p] - physics) <= 1e-12 * LinearAlgebra.norm(physics)
        @test LinearAlgebra.norm(z[m] - moving) <= 1e-12 * LinearAlgebra.norm(moving)
    end
end

# Whether two vectors hold the same numbers in every bit.
_same_bits(a::Vector{Float64}, b::Vector{Float64}) =
    reinterpret(UInt64, a) == reinterpret(UInt64, b)

# `W = J − M/(γΔt)` as the integrator forms it under a layout's mass matrix: one over
# the step's scale taken off the diagonal of the rows `differential` flags.
function _formed!(W, J, differential, γΔt)
    mass = LinearAlgebra.Diagonal(LumpedMass(Float64.(differential), Int[]))
    Integration.OrdinaryDiffEqDifferentiation.jacobian2W!(W, mass, γΔt, J)
    return W
end

@testset "the filter of a split solve that shares the structure of its W keeps no copy of it, leaves W as formed and forms the union of one that keeps a copy" begin
    mesh, τ = _SPLIT_MESH, _SPLIT_TOLERANCES
    p, m = findall(!, mesh), findall(mesh)
    structure = _split_matrix(grown = true)
    N, n = nnz(structure), size(structure, 2)
    # A Jacobian that holds one entry of each block far below the filter's bar, and
    # the same with those entries at their size.
    full = _split_matrix(phase = 1.0, grown = true)
    faint = copy(full)
    for (i, j) in ((p[1], p[6]), (m[2], m[6]), (m[1], p[9]), (p[12], m[1]))
        faint[i, j] = 1e-30
    end
    @test nnz(faint) == nnz(full) == N
    differential = [i % 5 != 0 for i = 1:n]
    b = _scaled_rhs(structure, τ)
    # The iteration serves the solves of the first pair of solvers, the factors of
    # the whole union those of the pair that refuses every solution of an iteration.
    for refuse in (false, true)
        # One matrix is the sharing solve's `W` from its start to its end, as the
        # integrator's is; the solve that keeps a copy is handed another at every
        # solve.
        W = copy(structure)
        shared = LinearSolve.init(
            LinearSolve.LinearProblem(W, b),
            SplitUMFPACK(; refuse, shared = true),
        )
        Integration.bind_tolerances!((; cache = (; linsolve = shared)), τ)
        Integration._bind!(shared.cacheval.inner, mesh)
        copied = _bound_split(structure, b, τ, mesh; refuse)
        cs, cc = shared.cacheval, copied.cacheval
        @test shared.A === W
        @test cs.prototype === W
        @test cc.prototype !== copied.A
        @test _same_bits(nonzeros(W), nonzeros(structure))
        # Beside the union and the factorization's state the sharing solve's filter
        # holds a bit an entry and at most three numbers a column, and no array of
        # the size of `W`.
        @test _filter_bytes(cs) - _array_bytes(W) <= 8cld(N, 64) + 24(n + 1)
        @test _filter_bytes(cc) >= 16N
        # The first `W`; the same Jacobian at half the step, the attempt after a
        # rejection; and a Jacobian whose faint entries have grown, which grows the
        # union.
        for (J, γΔt, growths, left_out) in
            ((faint, 0.02, 1, 4), (faint, 0.01, 1, 4), (full, 0.02, 2, 0))
            formed = copy(_formed!(W, J, differential, γΔt))
            @test formed[p[3], p[3]] == J[p[3], p[3]] - differential[p[3]] / γΔt
            shared.A = W
            copied.A = formed
            @test LinearSolve.solve!(shared).retcode === OrdinaryDiffEq.ReturnCode.Success
            @test LinearSolve.solve!(copied).retcode === OrdinaryDiffEq.ReturnCode.Success
            @test _same_bits(nonzeros(W), nonzeros(formed))
            @test cs.prototype === W
            @test cs.growths == cc.growths == growths
            @test cs.in_union == cc.in_union
            @test nnz(cs.union) == N - left_out
            @test cs.union.colptr == cc.union.colptr &&
                  rowvals(cs.union) == rowvals(cc.union)
            @test _same_bits(nonzeros(cs.union), nonzeros(cc.union))
            @test _same_bits(shared.u, copied.u)
            @test _counted(shared) == _counted(copied)
            @test cs.inner.whole_serves == cc.inner.whole_serves == refuse
            @test _own_residual(shared.u, formed, b, _scales(formed, τ)) <=
                  Integration.SPLIT_ACCEPT
        end
        @test (last(_counted(shared)) == 3) == refuse
    end
end

@testset "a split solve that shares the structure of its W refuses another matrix and its own W with another number of stored entries" begin
    structure = _split_matrix(grown = true)
    b = _scaled_rhs(structure, _SPLIT_TOLERANCES)
    fresh() = begin
        W = copy(structure)
        cache = LinearSolve.init(
            LinearSolve.LinearProblem(W, b),
            SplitUMFPACK(shared = true),
        )
        @test LinearSolve.solve!(cache).retcode === OrdinaryDiffEq.ReturnCode.Success
        W, cache
    end
    W, cache = fresh()
    cache.A = copy(W)
    @test_throws "W is not the matrix whose structure the solve shares" LinearSolve.solve!(
        cache,
    )
    # A stored entry dropped from the shared matrix itself, as a sparse broadcast
    # drops the entries that compute to zero.
    W, cache = fresh()
    W[2, 1] = 0.0
    SparseArrays.dropzeros!(W)
    @test nnz(W) == nnz(structure) - 1
    cache.A = W
    @test_throws "the stored entries of the W the solve shares have changed" LinearSolve.solve!(
        cache,
    )
    # A solve that keeps a copy takes both.
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(structure), b), SplitUMFPACK())
    for A in (copy(structure), W)
        cache.A = A
        @test LinearSolve.solve!(cache).retcode === OrdinaryDiffEq.ReturnCode.Success
    end
end

# A callback that keeps the integrator's linear solve, its own or its nonlinear
# solver's, with the `W` beside it, in `held` at every accepted step.
_keeping_solve(held) = DiscreteCallback(
    (u, t, integrator) -> true,
    integrator -> begin
        cache = integrator.cache
        hasproperty(cache, :nlsolver) && (cache = cache.nlsolver.cache)
        held[] = (cache.linsolve, cache.W)
    end;
    save_positions = (false, false),
)

@testset "the default solve of a mesh whose solve splits reads the structure of the integrator's W, and every other solve keeps a copy: $(name)" for (
    name,
    problem,
    options,
    policies,
    shares,
) in (
    ("a line", _slab(6), (;), (default_policy,), false),
    ("a moving line", _slab(6), (; use_ale = true), (default_policy,), false),
    ("a fixed section", _section(4, 3), (;), (default_policy,), false),
    (
        "a section under a prescribed mesh velocity",
        _inert_section(4, 3),
        (; use_ale = true, correction = PrescribedCorrection((x, t) -> -1e-4 * x)),
        (default_policy,),
        false,
    ),
    (
        "a moving slab",
        _charring_slab(6, 5),
        (; use_ale = true, closure = :column),
        (default_policy, fbdf_policy, kencarp4_policy),
        true,
    ),
)
    for policy in policies
        held = Ref{Any}(nothing)
        sol = Integration.solve(
            problem;
            integrator_policy = policy(),
            callback = _keeping_solve(held),
            options...,
        )
        @test sol.retcode === :Success
        linsolve, W = held[]
        c = linsolve.cacheval
        @test c isa Integration.StructuredCache
        @test linsolve.A === W
        @test (c.prototype === W) == shares
        @test (rowvals(c.prototype) === rowvals(W)) == shares
        shares || continue
        @test sol.raw_solution.alg.linsolve === SplitUMFPACK(shared = true)
        @test _filter_bytes(c) - _array_bytes(W) <= 8cld(nnz(W), 64) + 24(size(W, 2) + 1)
        # The same solve with the split named keeps a copy, and takes the steps and
        # the values of the one that shares, in every bit.
        named = Integration.solve(
            problem;
            integrator_policy = policy(SplitUMFPACK()),
            callback = _keeping_solve(held),
            options...,
        )
        linsolve, W = held[]
        @test named.raw_solution.alg.linsolve === SplitUMFPACK()
        @test linsolve.cacheval.prototype !== W
        @test named.retcode === :Success
        @test named.raw_solution.t == sol.raw_solution.t
        @test all(_same_bits.(named.raw_solution.u, sol.raw_solution.u))
        for count in (
            :accepted,
            :rejected,
            :jacobians,
            :linear_solves,
            :linear_products,
            :whole_factorizations,
        )
            @test getfield(named.statistics, count) == getfield(sol.statistics, count)
        end
    end
end

@testset "the split solve's rows are in units of the diagonal times the row's tolerance" begin
    mesh, τ = _SPLIT_MESH, _SPLIT_TOLERANCES
    regular = _split_matrix()
    # A zero diagonal in a row of the physics, whose pivot comes from the next row.
    zero_diagonal = copy(regular)
    zero_diagonal[4, 4] = 0.0
    b = _scaled_rhs(regular, τ)
    cache = _bound_split(regular, b, τ, mesh)
    unbound = LinearSolve.init(LinearSolve.LinearProblem(copy(regular), b), SplitUMFPACK())
    for W in (regular, zero_diagonal),
        (solver, tolerances) in ((cache, τ), (unbound, ones(18)))

        solver.A = W
        @test LinearSolve.solve!(solver).retcode === OrdinaryDiffEq.ReturnCode.Success
        c = solver.cacheval
        @test isempty(c.tolerance) == (solver === unbound)
        @test Vector(LinearAlgebra.diag(c.union)) == Vector(LinearAlgebra.diag(W))
        @test c.inner.scale == _scales(W, tolerances)
    end
    @test cache.cacheval.inner.scale[4] == inv(τ[4])
    @test unbound.cacheval.inner.scale[4] == 1.0
end

@testset "the split solve accepts the solution of an iteration that converged within its products, and checks it with one product more" begin
    mesh, τ = _SPLIT_MESH, _SPLIT_TOLERANCES
    W = _split_matrix(coupling = 0.042)
    ρ = _scales(W, τ)
    cache = _bound_split(W, _scaled_rhs(W, τ), τ, mesh)
    cache.A = W
    products = 0
    for phase in (0.0, 2.0)
        b = _scaled_rhs(W, τ, phase)
        # The premise: four rows of the physics hold entries on the mesh's columns, so
        # the fifth product solves the system to round-off, and `coupling` places the
        # residual of the fourth between the iteration's stop and the check's bound,
        # where a stop at the check's bound would keep its solution.
        least = _least_residuals(W, mesh, ρ, b)
        k = findfirst(<=(Integration.SPLIT_TOLERANCE), least)
        @test 1 <= k <= Integration.SPLIT_PRODUCTS
        @test Integration.SPLIT_TOLERANCE < least[k-1] <= Integration.SPLIT_ACCEPT
        cache.b = b
        sol = LinearSolve.solve!(cache)
        @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
        @test _solves(sol.u, W, b)
        @test _own_residual(sol.u, W, b, ρ) <= Integration.SPLIT_ACCEPT
        # On this W the estimate is the residual to round-off, so the solution kept
        # meets the iteration's own stop.
        @test _own_residual(sol.u, W, b, ρ) <= Integration.SPLIT_TOLERANCE
        products += k + 1
        @test _counted(cache) == (products, 0)
    end
    cache.b = zeros(18)
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
    @test all(iszero, sol.u)
    @test _counted(cache) == (products, 0)
end

# The bytes one more solve of the `W` at hand allocates.
_solve_bytes(cache) = @allocated LinearSolve.solve!(cache)

@testset "the split solve factors the whole union where its iteration has not converged in its products, and serves that W's other solves from it" begin
    # `[I −D; I I]`: the preconditioned operator's physics block is `I + D`. With
    # twelve distinct eigenvalues from 1.1 to 6 the iteration contracts by about 0.4
    # a product; with one it solves the system in two.
    n = 12
    unit = sparse(1.0LinearAlgebra.I, n, n)
    W(D) = [unit sparse(1:n, 1:n, -D); unit unit]
    spread, even = W(range(0.1, 5.0; length = n)), W(fill(0.1, n))
    mesh, τ = BitVector(i > n for i = 1:2n), ones(2n)
    b, second = sin.(1.0:2n), cos.(1.0:2n)
    @test _least_residuals(spread, mesh, ones(2n), b)[Integration.SPLIT_PRODUCTS] >
          Integration.SPLIT_TOLERANCE
    cache = _bound_split(spread, b, τ, mesh)
    s = cache.cacheval.inner
    cache.A = spread
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
    @test _solves(sol.u, spread, b)
    # An iteration that has not converged leaves no solution to check.
    @test _counted(cache) == (Integration.SPLIT_PRODUCTS, 1)
    @test s.whole_serves
    cache.b = second
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
    @test _solves(sol.u, spread, second)
    @test _solve_bytes(cache) == 0
    @test _counted(cache) == (Integration.SPLIT_PRODUCTS, 1)
    # The next W is within the union, and the split serves it: two products and the
    # check's.
    cache.A = even
    sol = LinearSolve.solve!(cache)
    @test cache.cacheval.growths == 1
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
    @test _solves(sol.u, even, second)
    @test !s.whole_serves
    @test _counted(cache) == (Integration.SPLIT_PRODUCTS + 3, 1)
end

@testset "a split solve whose blocks do not factor takes the whole union; one whose union is singular, or whose right-hand side is not finite, returns NaN as infeasible" begin
    n = 4
    rank(A) = LinearAlgebra.rank(Matrix(A))
    band = sparse([i == j ? 4.0 : abs(i - j) == 1 ? -1.0 : 0.0 for i = 1:n, j = 1:n])
    unit = sparse(1.0LinearAlgebra.I, n, n)
    # A zero block whose diagonal is stored.
    empty = copy(unit)
    fill!(nonzeros(empty), 0.0)
    repeated = copy(band)
    repeated[2, :] = repeated[1, :]
    mesh, τ = BitVector(i > n for i = 1:2n), ones(2n)
    b = sin.(1.0:2n)
    for (W, blocks, whole, iterated) in (
        # A saddle point, in the mesh's block and in the physics': the union regular.
        ([band unit; unit empty], (n, 0), 2n, false),
        ([empty unit; unit band], (0, n), 2n, false),
        # Regular blocks of a singular union, whose elimination is exact.
        ([unit 2.0unit; 0.5unit unit], (n, n), n, true),
        # A repeated row of the physics, in the physics' block and in the union.
        ([repeated empty; unit band], (n - 1, n), 2n - 1, false),
    )
        @test (rank(W[1:n, 1:n]), rank(W[(n+1):2n, (n+1):2n])) == blocks
        @test rank(W) == whole
        cache = _bound_split(W, b, τ, mesh)
        cache.A = W
        sol = LinearSolve.solve!(cache)
        if whole == 2n
            @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
            @test _solves(sol.u, W, b)
        else
            @test sol.retcode === OrdinaryDiffEq.ReturnCode.Infeasible
            @test all(isnan, sol.u)
        end
        products, wholes = _counted(cache)
        @test wholes == 1
        @test iterated ? 1 <= products <= Integration.SPLIT_PRODUCTS : products == 0
    end
    # A right-hand side that is not finite is not iterated on, and no factorization
    # is spent on it; the W serves the next one.
    W = [band unit; 0.1unit band]
    cache = _bound_split(W, b, τ, mesh)
    cache.A = W
    cache.b = vcat(b[1:(2n-1)], NaN)
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Infeasible
    @test all(isnan, sol.u)
    @test _counted(cache) == (0, 0)
    cache.b = b
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
    @test _own_residual(sol.u, W, b, _scales(W, τ)) <= Integration.SPLIT_ACCEPT
    @test last(_counted(cache)) == 0
end

# What UMFPACK's analysis of a copy of `A` under `ordering` counts and orders, by the
# symmetric strategy: the entries of `L` and `U` that strategy counts, its bound on
# them for any pivots, and the order of the factors' columns.
function _analysed(A, ordering)
    LSS = SparseArrays.LibSuiteSparse
    control = Integration._umfpack_control()
    control[SparseArrays.UMFPACK.JL_UMFPACK_ORDERING] = ordering
    F = LinearAlgebra.lu(copy(A); control)
    @test F.info[LSS.UMFPACK_ORDERING_USED+1] == ordering
    return (;
        entries = F.info[LSS.UMFPACK_SYMMETRIC_LUNZ+1],
        bound = F.info[LSS.UMFPACK_LNZ_ESTIMATE+1] + F.info[LSS.UMFPACK_UNZ_ESTIMATE+1],
        columns = F.q,
    )
end

# A box of 6 × 6 × 7 unknowns, each coupled to the two before and the two after it
# along every axis, its diagonal dominant.
function _reaching_box()
    near(n) = sparse([0 < abs(i - j) <= 2 ? -1.0 : 0.0 for i = 1:n, j = 1:n])
    unit(n) = sparse(1.0LinearAlgebra.I, n, n)
    plane = kron(unit(6), near(6)) + kron(near(6), unit(6))
    return kron(unit(7), plane) + kron(near(7), unit(36)) + 14.0unit(252)
end

@testset "the split solve analyses the physics block under the better of AMD and METIS by the symmetric strategy's count, the mesh block under AMD" begin
    LSS = SparseArrays.LibSuiteSparse
    amd, metis = LSS.UMFPACK_ORDERING_AMD, LSS.UMFPACK_ORDERING_METIS
    # Two matrices the orderings rank apart, found by listing both counts over small
    # lattices and Kronecker sums of bands. On a lattice of 18 × 6 cells of two
    # unknowns AMD has the fewer entries by a fifth, and UMFPACK's bounds rank the
    # two the other way; on a box whose couplings reach two unknowns METIS has the
    # fewer by a seventh.
    lattice, box = _block_lattice(18, 6, 2), _reaching_box()
    for (physics, moving, better) in ((lattice, box, amd), (box, lattice, metis))
        np, nm = size(physics, 1), size(moving, 1)
        coupling = sparse(1:min(np, nm), 1:min(np, nm), 0.1, nm, np)
        W = [physics coupling'; coupling moving]
        under = Dict(o => _analysed(physics, o) for o in (amd, metis))
        other = better == amd ? metis : amd
        @test under[better].entries < under[other].entries
        better == amd && @test under[metis].bound < under[amd].bound
        @test under[amd].columns != under[metis].columns
        b = sin.(1.0:(np+nm))
        mesh = BitVector(i > np for i = 1:(np+nm))
        cache = _bound_split(W, b, ones(np + nm), mesh; refuse = true)
        cache.A = W
        sol = LinearSolve.solve!(cache)
        @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
        s = cache.cacheval.inner
        @test s.wholes == 1
        @test s.pp.q == under[better].columns
        @test s.mm.q == _analysed(moving, amd).columns != _analysed(moving, metis).columns
        # The whole union, factored where the check refuses the split's solution.
        union = cache.cacheval.union
        whole = Dict(o => _analysed(union, o) for o in (amd, metis))
        @test whole[amd].entries != whole[metis].entries
        fewer = whole[amd].entries < whole[metis].entries ? amd : metis
        @test s.whole.q == whole[fewer].columns
    end
end

@testset "the time derivative of the right-hand side" begin
    _problem(q; tspan = (0.0, 10.0), dt_initial = 1e-4) = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 6),
        material = _slab(6).material,
        bc_set = BoundaryConditionSet(
            thermal = (top = RadiativeFluxBC(q), bottom = AdiabaticBC()),
        ),
        tspan = tspan,
        dt_initial = dt_initial,
    )
    time_free = setup(_problem(5e4); use_ale = true)
    timed = setup(_problem(t -> 5e4 + 1e3t); use_ale = true)
    @test !Integration._reads_time(time_free)
    @test Integration._reads_time(timed)
    rhs!(cp) = (du, u, p, t) -> residual!(du, u, cp.def, t, cp.ws)
    # Without a time in the residual, its value at two times is the same bits,
    # so the zero the method reads is exact.
    a, b = zero(time_free.u0), zero(time_free.u0)
    rhs!(time_free)(a, time_free.u0, nothing, 1.0)
    rhs!(time_free)(b, time_free.u0, nothing, 2.0)
    @test a == b
    dT = ones(length(time_free.u0))
    Integration._time_derivative(rhs!(time_free), time_free)(dT, time_free.u0, nothing, 1.0)
    @test iszero(dT)
    # With one, the forward difference, and backward at the end of the span.
    h = sqrt(eps(Float64))
    dT = zero(timed.u0)
    derivative! = Integration._time_derivative(rhs!(timed), timed)
    a, b = zero(dT), zero(dT)
    derivative!(dT, timed.u0, nothing, 1.0)
    rhs!(timed)(a, timed.u0, nothing, 1.0 + h)
    rhs!(timed)(b, timed.u0, nothing, 1.0)
    @test dT == (a .- b) ./ h
    @test any(!iszero, dT)
    derivative!(dT, timed.u0, nothing, 10.0)
    step = 10.0 * h
    rhs!(timed)(a, timed.u0, nothing, 10.0 - step)
    rhs!(timed)(b, timed.u0, nothing, 10.0)
    @test dT == (a .- b) ./ (-step)
    # The difference stays inside the span, whatever the size of the state.
    @test Integration._time_step(1.0, 0.0, 10.0) == h
    @test Integration._time_step(1e4 - 1e-4, 0.0, 1e4) == -(1e4 - 1e-4) * h
    @test Integration._time_step(0.0, 0.0, 1e-3) == h
    @test Integration._time_step(0.0, 0.0, 1e-9) == 1e-9
    @test Integration._time_step(1e-9, 0.0, 1e-9) == -1e-9
    for energy_state in (:temperature, :enthalpy), t_end in (1e-3, 1e-6)
        seen = Float64[]
        flux = t -> begin
            push!(seen, t)
            return 3e4 * sqrt(t)
        end
        short = _problem(flux; tspan = (0.0, t_end), dt_initial = t_end / 100)
        sol = Integration.solve(short; energy_state)
        @test sol.retcode === :Success
        @test minimum(seen) >= 0.0
        @test maximum(seen) <= t_end + 4eps(t_end)
    end
    # A function of the temperature is no reason to difference in time.
    lawed = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 6),
        material = _slab(6).material,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeBC(ε = T -> 0.9, T_inf = 900.0),
                bottom = AdiabaticBC(),
            ),
        ),
        tspan = (0.0, 10.0),
    )
    @test !Integration._reads_time(setup(lawed))
    # The right-hand sides the difference runs are in the statistics.
    free = Integration.solve(_problem(5e4)).statistics
    reading = Integration.solve(_problem(t -> 5e4)).statistics
    @test reading.accepted == free.accepted
    @test reading.rhs_evaluations - free.rhs_evaluations >= free.accepted
    # In the enthalpy form a difference of residuals from different warm starts
    # would read round-off as a time derivative. A constant written as a function
    # of the time is then the same solve, down to the bits, at a tight tolerance.
    _conducting(q) = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 100),
        material = Material(
            name = :conducting,
            components = (
                SolidComponent(:solid, ρ = 1000.0, c = 1400.0, k = 0.2, α = 1.0),
            ),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(q; absorptivity = 1.0, distribution = Collimated()) + ConvectiveBC(h = 20.0, T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
        ),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 1000.0],
        tspan = (0.0, 180.0),
    )
    tight = (
        energy_state = :enthalpy,
        radiation_model = RADIATIVE_TRANSFER,
        abstol = 1e-12,
        reltol = 1e-10,
    )
    constant = Integration.solve(_conducting(25e3); tight...)
    written = Integration.solve(_conducting(t -> 25e3); tight...)
    @test written.statistics.accepted == constant.statistics.accepted
    @test written.statistics.rejected == constant.statistics.rejected == 0
    @test written.raw_solution.u[end] == constant.raw_solution.u[end]
    # The difference leaves the warm start as it found it.
    enthalpy = setup(_conducting(t -> 25e3); energy_state = :enthalpy)
    enthalpy.ws.T_warm .+= 1e-9
    warm = copy(enthalpy.ws.T_warm)
    Integration._time_derivative(rhs!(enthalpy), enthalpy)(
        zero(enthalpy.u0),
        enthalpy.u0,
        nothing,
        1.0,
    )
    @test enthalpy.ws.T_warm == warm
end

@testset "the domain test's residual serves the next step" begin
    cp = setup(_slab(6))
    check = DomainCheck(cp)
    u = copy(cp.u0)
    du, fresh = zero(u), zero(u)
    Integration.evaluate!(check, u, 1.0)
    @test Integration.reuse!(du, check, u, 1.0)
    residual!(fresh, u, cp.def, 1.0, cp.ws)
    @test du == fresh
    # Only at that state and time, and not once an event has dropped it.
    @test !Integration.reuse!(du, check, u, 2.0)
    moved = copy(u)
    moved[1] += 1e-12
    @test !Integration.reuse!(du, check, moved, 1.0)
    Integration.forget!(check)
    @test !Integration.reuse!(du, check, u, 1.0)
    # What it serves costs no evaluation; what it does not is one.
    check = DomainCheck(cp)
    Integration.evaluate!(check, u, 1.0)
    @test check.evaluations[] == 1
    @test Integration.right_hand_side!(du, check, u, 1.0) === du
    @test check.evaluations[] == 1
    Integration.right_hand_side!(du, check, u, 2.0)
    @test check.evaluations[] == 2
    residual!(fresh, u, cp.def, 2.0, cp.ws)
    @test du == fresh
end

# The KLU factorization in Rosenbrock's linear cache, a new object exactly
# when KLU analyses afresh.
_klu(cacheval) = cacheval
_klu(cacheval::Integration.StructuredCache) = cacheval.inner.cacheval

@testset "one KLU analysis per growth of the union, use_ale = $ale" for ale in (true, false)
    problem = _slab(12)
    @test default_linear_solver(problem.mesh.topology) isa StructuredKLU
    function factored(linear_solver)
        factorizations = UInt[]
        last = Ref{Any}(nothing)
        probe = DiscreteCallback(
            (u, t, integrator) -> true,
            integrator -> begin
                local cacheval = integrator.cache.linsolve.cacheval
                push!(factorizations, objectid(_klu(cacheval)))
                last[] = cacheval
            end;
            save_positions = (false, false),
        )
        sol = Integration.solve(
            problem;
            use_ale = ale,
            integrator_policy = default_policy(linear_solver),
            callback = probe,
            # Adaptive step times can differ by roundoff across factorizations.
            # Compare the trajectories at common physical times.
            saveat = collect(range(problem.tspan...; length = 21)),
            abstol = 1e-8,
            reltol = 1e-6,
        )
        return sol, length(unique(factorizations)), last[]
    end
    structured, n_structured, c = factored(default_linear_solver(problem.mesh.topology))
    plain, _, c_plain = factored(KLUFactorization())
    umfpack, _, c_umfpack = factored(UMFPACKFactorization())
    @test structured.retcode === :Success
    @test structured.raw_solution.alg.linsolve isa StructuredKLU
    @test c isa Integration.StructuredCache
    # An explicit linear solver is the one the integrator factors with.
    @test plain.raw_solution.alg.linsolve isa KLUFactorization
    @test !(c_plain isa Integration.StructuredCache)
    @test umfpack.retcode === :Success
    @test umfpack.raw_solution.alg.linsolve isa UMFPACKFactorization
    @test c_umfpack isa SparseArrays.UMFPACK.UmfpackLU
    @test 1 <= n_structured <= c.growths
    @test count(c.in_union) == nnz(c.union) < nnz(c.prototype)
    @test all(j -> j in rowvals(c.union)[nzrange(c.union, j)], 1:size(c.union, 2))
    @test structured.statistics.accepted == plain.statistics.accepted
    @test structured.statistics.rejected == plain.statistics.rejected
    @test structured.t == plain.t == umfpack.t
    @test maximum(abs, structured.T .- plain.T) <= 1e-9
    @test maximum(abs, structured.T .- umfpack.T) <= 1e-9
end

include(joinpath(@__DIR__, "..", "helpers", "split_acceptance.jl"))

@testset "the split solve takes the whole factorization where its solution's own residual is above its bound, though its iteration's estimate is below its stop" begin
    # A preconditioner nearly singular under a well conditioned W: the iteration's
    # vectors are of the order of 1e10 and cancel in its solution, so the round-off of
    # its products and of that sum, which its estimate does not hold, is far above the
    # bound. The iteration stops after k = 7 products on an estimate of 1.9e-12 of the
    # right-hand side's norm, and the residual of its solution is 1.6e-5 of it (1.4e-12
    # and 6.2e-6 on Julia 1.10).
    (; W, mesh, τ, b) = SPLIT_ACCEPTANCE
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(W), copy(b)), SplitUMFPACK())
    Integration.bind_tolerances!((; cache = (; linsolve = cache)), τ)
    c = cache.cacheval
    s = c.inner
    Integration._bind!(s, mesh)
    # A residual in the solve's units, over the right-hand side's norm.
    ρ = 1 ./ (abs.(LinearAlgebra.diag(W)) .* τ)
    norm = LinearAlgebra.norm
    residual(x, b) = norm(ρ .* (b - W * x)) / norm(ρ .* b)
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
    @test s.wholes == 1
    @test residual(sol.u, b) <= Integration.SPLIT_ACCEPT
    @test _solves(sol.u, W, b)
    products = s.products
    # The iteration alone, on the blocks the solve factored: it converges on its
    # estimate with products to spare, and the check, with one product more, refuses
    # the solution it forms.
    @test c.union == W
    x = zeros(length(b))
    @test !Integration._gmres!(x, s, c.union, b, false)
    @test s.products == 2products
    k = products - 1
    @test k + 1 < Integration.SPLIT_PRODUCTS
    @test abs(s.g[k+1]) <= Integration.SPLIT_TOLERANCE * norm(ρ .* b)
    @test residual(x, b) > Integration.SPLIT_ACCEPT
    # Another right-hand side of the same W is the whole factors' to solve.
    products = s.products
    cache.b = reverse(b)
    sol = LinearSolve.solve!(cache)
    @test sol.retcode === OrdinaryDiffEq.ReturnCode.Success
    @test s.products == products
    @test s.wholes == 1
    @test residual(sol.u, cache.b) <= Integration.SPLIT_ACCEPT
    @test _solves(sol.u, W, cache.b)
end

# ============================================================================
# A Jacobian whose evaluation raises a transport failure
# ============================================================================

# `problem` with the thermal condition `top` on its top.
_with_top(problem, top) = PyrolysisProblem(
    mesh = problem.mesh,
    material = problem.material,
    bc_set = BoundaryConditionSet(
        thermal = merge(problem.bc_set.thermal, (; top)),
        mass = problem.bc_set.mass,
    ),
    T_initial = problem.T_initial,
    ξ_initial = problem.ξ_initial,
    tspan = problem.tspan,
)

# A heat flux that raises a transport failure between 1 and 2 s, and an error of
# another kind between 3 and 4 s.
function _failing_flux(t)
    1 < t < 2 && throw(TransportFailure(:planted, "flux at t = $t"))
    3 < t < 4 && error("flux at t = $t")
    return 3e4
end

# A line and a fixed section with gas, and a section that moves, whose state holds
# positions the closure never moves; each with the linear solver it is solved by.
const _FAILING_JACOBIANS = (
    ("a line with gas", _slab(6; κ = 1e-12), (; use_ale = true), StructuredKLU()),
    ("a section with gas", _section(4, 3; κ = 1e-12), (;), StructuredUMFPACK()),
    (
        "a moving section",
        _charring_slab(6, 5),
        (; use_ale = true, closure = :column),
        SplitUMFPACK(),
    ),
)

function _failed_jacobian(problem, options)
    cp = setup(_with_top(problem, HeatFluxBC(_failing_flux)); options...)
    check, cj, u = DomainCheck(cp), cp.jacobian, cp.u0
    monitor = check.monitor
    expected = copy(jac_prototype(cj))
    jacobian!(expected, cj, u, 0.5)
    J = copy(jac_prototype(cj))
    @test Integration.evaluate_jacobian!(J, check, cj, u, 0.5) === J
    @test isequal(J, expected)
    @test all(isfinite, nonzeros(J))
    @test monitor.transport == 0
    # The pattern holds the diagonal of every column, and that alone where the closure
    # never moves the unknown.
    prototype = jac_prototype(cj)
    @test all(col -> col in rowvals(prototype)[nzrange(prototype, col)], axes(prototype, 2))
    held = Pyrolysis.ColoredJacobian._held_unknowns(cp.def)
    held === nothing || @test all(
        col -> rowvals(prototype)[nzrange(prototype, col)] == [col],
        findall(held),
    )
    # The failure is recorded, and is NaN on the diagonal alone.
    @test Integration.evaluate_jacobian!(J, check, cj, u, 1.5) === J
    @test J.colptr == prototype.colptr && rowvals(J) == rowvals(prototype)
    diagonal = [rowvals(J)[k] == col for col in axes(J, 2) for k in nzrange(J, col)]
    @test count(diagonal) == size(J, 2) < nnz(J)
    @test all(isnan, nonzeros(J)[diagonal])
    @test all(iszero, nonzeros(J)[.!diagonal])
    @test monitor.transport == 1
    @test monitor.transport_t == 1.5
    @test monitor.transport_message == "gas transport planted: flux at t = 1.5"
    # An error that is no transport failure leaves the call.
    @test_throws ErrorException("flux at t = 3.5") Integration.evaluate_jacobian!(
        J,
        check,
        cj,
        u,
        3.5,
    )
    @test monitor.transport == 1
    return held
end

@testset "a Jacobian whose evaluation raises a transport failure holds NaN on its diagonal alone: $(name)" for (
        name,
        problem,
        options,
        _,
    ) in _FAILING_JACOBIANS

    held = _failed_jacobian(problem, options)
    # Both coordinates of the seven nodes the columns start from, and the lateral one of
    # every other node.
    @test (held === nothing ? 0 : count(held)) == (name == "a moving section" ? 49 : 0)
end

# A linear solve of the matrix the integrator forms from a Jacobian, then of the one it
# forms from a failed Jacobian, then of the first again.
function _failed_union(problem, options, solver)
    cp = setup(_with_top(problem, HeatFluxBC(_failing_flux)); options...)
    check, cj, layout = DomainCheck(cp), cp.jacobian, cp.def.layout
    prototype = jac_prototype(cj)
    M = all(States.is_differential(layout)) ? LinearAlgebra.I : States.mass_matrix(layout)
    function W(t)
        J = Integration.evaluate_jacobian!(copy(prototype), check, cj, cp.u0, t)
        A = copy(prototype)
        Integration.OrdinaryDiffEqDifferentiation.jacobian2W!(A, M, 1e-3, J)
        return A
    end
    b = zeros(length(cp.u0))
    residual!(b, cp.u0, cp.def, 0.5, cp.ws)
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(prototype), b), solver)
    integrator = (; cache = (; linsolve = cache))
    Integration.bind_tolerances!(integrator, cp.abstol)
    Integration.bind_mesh_unknowns!(integrator, layout)
    c = cache.cacheval
    solution(A) = (cache.A = A; copy(LinearSolve.solve!(cache).u))
    @test all(isfinite, solution(W(0.5)))
    in_union, growths = copy(c.in_union), c.growths
    @test size(prototype, 2) < count(in_union) < nnz(prototype)
    @test !any(isfinite, solution(W(1.5)))
    @test check.monitor.transport == 1
    @test c.in_union == in_union
    @test c.growths == growths
    @test nnz(c.union) == count(in_union)
    @test all(isfinite, solution(W(0.5)))
    return nothing
end

@testset "a failed Jacobian leaves the structured solve's union as it was: $(nameof(typeof(solver))), $(name)" for (
        name,
        problem,
        options,
        solver,
    ) in _FAILING_JACOBIANS

    _failed_union(problem, options, solver)
end

# An emissivity of 0.9 at every surface temperature that, once `armed`, raises a
# transport failure at the first evaluation that carries a Jacobian's partials, and at
# no other.
mutable struct _FailingEmissivity <: Function
    armed::Bool
    raised::Int
end

function (ε::_FailingEmissivity)(T)
    if ε.armed && T isa ForwardDiff.Dual{Pyrolysis.ColoredJacobian.JacobianTag}
        ε.armed = false
        ε.raised += 1
        throw(TransportFailure(:planted, "emissivity"))
    end
    return 0.9
end

# The solve of a line whose Jacobian fails once, at the start of the step after the
# accepted step `at`, and its linear solve's cache as the solve leaves it.
function _solve_failing_jacobian(at)
    emissivity = _FailingEmissivity(false, 0)
    problem = _with_top(
        _slab(6; κ = 1e-12),
        HeatFluxBC(3e4) + RadiativeBC(ε = emissivity, T_inf = 300.0),
    )
    steps, held = Ref(0), Ref{Any}(nothing)
    arming = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> begin
            steps[] += 1
            steps[] == at && (emissivity.armed = true)
            held[] = Integration._structured_cache(integrator.cache)
        end;
        save_positions = (false, false),
    )
    sol = Integration.solve(problem; use_ale = true, callback = arming)
    return sol, held[], emissivity.raised
end

@testset "a solve whose Jacobian fails once refuses that step and goes on, its union no larger" begin
    clean, c_clean, raised = _solve_failing_jacobian(0)
    @test clean.retcode === :Success
    @test clean.statistics.transport_rejections == raised == 0
    @test nnz(c_clean.union) < nnz(c_clean.prototype)
    @test _refused(clean) == 0
    failed, c, raised = _solve_failing_jacobian(clean.statistics.accepted ÷ 2)
    @test raised == 1
    # The integrator evaluates a Jacobian that failed again when it takes the step again.
    @test failed.retcode === :Success
    @test failed.statistics.transport_rejections == 1
    @test _refused(failed) == 1
    @test nnz(c.union) == count(c.in_union) <= nnz(c_clean.union)
    @test c.growths <= c_clean.growths
end
