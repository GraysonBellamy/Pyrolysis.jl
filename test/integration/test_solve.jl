using Test
using LinearAlgebra
using Pyrolysis
using Pyrolysis.Materials: DepletionLimiter, STEFAN_BOLTZMANN
using Pyrolysis.States
using Pyrolysis.Meshes: n_cells
using Pyrolysis.States: StateLayout, state_length
using Pyrolysis.Assembly
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian
using Pyrolysis.Integration
using OrdinaryDiffEq: ODEFunction, ODEProblem
import OrdinaryDiffEq
using OrdinaryDiffEqSDIRK: KenCarp4

# Two closed cells exchanging heat by conduction, with a temperature-dependent
# heat capacity: summed enthalpy is a linear invariant.
function _two_cells()
    c = LinearProperty(400.0, 2.0)
    solid = SolidComponent(:s, ρ = 1000.0, c = c, k = 50.0)
    mat = Material(name = :pair, components = (solid,), reactions = ())
    mesh = uniform_mesh(0.02, 2)
    return PyrolysisProblem(
        mesh = mesh,
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
        ),
        T_initial = z -> z < 0.01 ? 1000.0 : 300.0,
        ξ_initial = [z -> 1000.0],
        tspan = (0.0, 40.0),
    )
end

function _enthalpy(cp, u)
    layout, s = cp.def.layout, cp.def.setup
    ds = cp.ws.derived
    derive!(ds, u, layout, s)
    return sum(
        ds.m[1, i] * sensible_enthalpy(s.laws.h[1], ds.T[i]) for i = 1:n_cells(layout)
    )
end

function _fixed_step(cp, dt)
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    f = ODEFunction(
        (du, u, p, t) -> residual!(du, u, def, t, ws);
        jac = (J, u, p, t) -> jacobian!(J, cj, u, t),
        jac_prototype = jac_prototype(cj),
    )
    prob = ODEProblem(f, cp.u0, (0.0, 40.0))
    return OrdinaryDiffEq.solve(
        prob,
        KenCarp4(autodiff = OrdinaryDiffEq.AutoFiniteDiff());
        adaptive = false,
        dt = dt,
        reltol = 1e-12,
        abstol = 1e-14,
    )
end

@testset "energy forms: invariant to round-off, temperature form at fourth order" begin
    errors = Float64[]
    for dt in (0.5, 0.25, 0.125)
        cpH = Integration.setup(_two_cells(); energy_state = :enthalpy)
        H0 = _enthalpy(cpH, cpH.u0)
        solH = _fixed_step(cpH, dt)
        @test solH.retcode == OrdinaryDiffEq.ReturnCode.Success
        @test maximum(abs(_enthalpy(cpH, u) - H0) for u in solH.u) <= 1e-12 * abs(H0)
        cpT = Integration.setup(_two_cells(); energy_state = :temperature)
        solT = _fixed_step(cpT, dt)
        @test solT.retcode == OrdinaryDiffEq.ReturnCode.Success
        push!(errors, maximum(abs(_enthalpy(cpT, u) - H0) for u in solT.u) / abs(H0))
    end
    @test errors[1] > 1e-10
    orders = log2.(errors[1:2] ./ errors[2:3])
    @test all(p -> 3.5 < p < 4.6, orders)
end

# One reacting cell between Dirichlet faces, as the kinetics cases use it.
function _reacting_cell()
    a = SolidComponent(:a, ρ = 1000.0, c = 1000.0, k = 0.5)
    b = SolidComponent(:b, ρ = 1000.0, c = 1000.0, k = 0.5)
    mat = Material(
        name = :cell,
        components = (a, b),
        reactions = (Reaction(:r, 1 => 2; A = 0.5, E = 0.0, h = 0.0),),
        depletion_limiter = DepletionLimiter(enabled = false),
    )
    mesh = uniform_mesh(1e-3, 1)
    bcs = BoundaryConditionSet(
        thermal = (top = DirichletThermalBC(400.0), bottom = DirichletThermalBC(400.0)),
    )
    return PyrolysisProblem(
        mesh = mesh,
        material = mat,
        bc_set = bcs,
        T_initial = z -> 400.0,
        ξ_initial = [z -> 1000.0, z -> 0.0],
        tspan = (0.0, 4.0),
        output_times = [0.0, 1.0, 2.0, 4.0],
    )
end

@testset "solve: kinetics through the adapter, both energy forms" begin
    for energy in (:temperature, :enthalpy)
        problem = _reacting_cell()
        positions = copy(problem.mesh.positions)
        sol = Integration.solve(
            problem;
            energy_state = energy,
            abstol = 1e-12,
            reltol = 1e-10,
        )
        @test sol.retcode === :Success
        @test sol.t == [0.0, 1.0, 2.0, 4.0]
        @test maximum(abs(sol.ξ[1, 1, k] - 1000.0 * exp(-0.5 * sol.t[k])) for k = 1:4) <
              1e-6
        @test maximum(abs(sum(sol.ξ[:, 1, k]) - 1000.0) for k = 1:4) < 1e-10
        @test maximum(abs.(sol.T .- 400.0)) < 1e-9
        @test sol.statistics.accepted > 0
        # The caller's problem is not touched.
        @test problem.mesh.positions == positions
    end
    @test_throws MethodError Integration.solve(_reacting_cell(); bogus = 1)
    @test_throws ArgumentError Integration.solve(
        _reacting_cell();
        use_ale = true,
        correction = PrescribedCorrection((x, t) -> 0.0),
    )
    @test_throws ArgumentError Integration.solve(
        _reacting_cell();
        use_ale = true,
        min_thickness = 0.0,
    )
    @test_throws ArgumentError Integration.solve(_reacting_cell(); energy_state = :entropy)
end

@testset "outputs: face temperatures from the boundary balances" begin
    solid = SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.4)
    mat = Material(name = :heated, components = (solid,), reactions = ())
    L, n, q = 0.01, 10, 2e4
    problem = PyrolysisProblem(
        mesh = uniform_mesh(L, n),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(q), bottom = AdiabaticBC()),
        ),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 800.0],
        tspan = (0.0, 20.0),
        output_times = [0.0, 10.0, 20.0],
    )
    sol = Integration.solve(problem; abstol = 1e-10, reltol = 1e-8)
    @test sol.retcode === :Success
    @test sol.solve_time > 0
    # Prescribed flux: T_s = T_cell + q d / k with d the half cell; adiabatic:
    # the face temperature is the cell temperature.
    @test sol.surface_T ≈ sol.T[end, :] .+ q * (L / n / 2) / 0.4 rtol = 1e-12
    @test sol.boundary_T[:bottom] == sol.T[1, :]
    @test sol.surface_T == sol.boundary_T[:top]
    @test sol.cell_centers[:, end] ≈ collect(range(L / 2n, L - L / 2n, length = n))
    # The prescribed flux is what the surface applies and conducts.
    @test sol.extras.surface_heat_flux_net == fill(q, 3)
    @test sol.extras.surface_heat_flux_conduction ≈ fill(q, 3) rtol = 1e-12
    @test sol.extras.back_temperature == sol.boundary_T[:bottom]
    @test sol.extras.back_heat_flux == zeros(3)
    @test sol.mass_loss_rate == zeros(3)
    # The inert column's mass per unit area, ρ L, at every saved time.
    @test sol.extras.total_mass ≈ fill(800.0 * L, 3) rtol = 1e-12
    @test sol.extras.live_cells == fill(n, 3)
    @test isempty(sol.extras.deactivation_times)
end

@testset "outputs: the surface-flux decomposition and the mass-loss rate" begin
    solid = SolidComponent(
        :s,
        ρ = 800.0,
        φ = 0.3,
        c = 1200.0,
        k = 0.4,
        ε = 0.9,
        α = 2.0,
        λ = 1e-6,
    )
    gas = GaseousComponent(:g, M = 0.03, c = 1000.0, k = 0.02)
    rxn = Reaction(:gasify, 1 => 2; A = 1e8, E = 1.2e5, h = 1e5)
    mat = Material(name = :charring, components = (solid, gas), reactions = (rxn,))
    h_back, T_back_inf = 5.0, 300.0
    deck(distribution) = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 12),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(4e4; distribution) +
                      RadiativeBC(T_inf = 300.0) +
                      ConvectiveBC(h = 10.0, T_inf = 300.0),
                bottom = ConvectiveBC(h = h_back, T_inf = T_back_inf),
            ),
            mass = (
                top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = z -> 500.0,
        ξ_initial = [z -> 800.0, z -> 0.0],
        tspan = (0.0, 60.0),
        output_times = collect(0.0:10.0:60.0),
    )
    for (radiation_model, distribution) in (
        (SURFACE_ABSORPTION, Diffuse()),
        (RADIATIVE_TRANSFER, Diffuse()),
        (RADIATIVE_TRANSFER, Collimated()),
    )
        sol = Integration.solve(
            deck(distribution);
            radiation_model,
            abstol = 1e-8,
            reltol = 1e-6,
        )
        @test sol.retcode === :Success
        x = sol.extras
        # The decomposition sums to the applied flux, which the surface balance
        # conducts into the cell.
        @test x.surface_heat_flux_net ≈
              x.surface_heat_flux_absorbed .- x.surface_heat_flux_reradiation .-
              x.surface_heat_flux_convection rtol = 1e-12
        @test x.surface_heat_flux_net ≈ x.surface_heat_flux_conduction rtol = 1e-8
        @test all(>(0), x.surface_heat_flux_convection[2:end])
        if radiation_model === RADIATIVE_TRANSFER
            # Radiation crosses the face through the radiation rows, not the
            # surface balance: the heater, diffuse or as a beam, and the
            # surroundings enter at the exposed cell's emissivity (its
            # absorptivity for the beam), and the convective back is a mirror.
            # The mirror's row and the beam's entering row (at a constant
            # emissivity) are linear in the fluxes with constant coefficients,
            # so the interpolated saved states hold them to round-off.
            @test all(iszero, x.surface_heat_flux_absorbed)
            @test all(iszero, x.surface_heat_flux_reradiation)
            @test x.radiation_absorbed ≈
                  x.surface_emissivity .* (4e4 + STEFAN_BOLTZMANN * 300.0^4) rtol = 1e-12
            @test all(>(0), x.radiation_emitted)
            @test all(x.radiation_emitted .< x.radiation_absorbed)
            @test maximum(abs, x.radiation_back) <= 1e-10 * 4e4
        else
            @test all(>(0), x.surface_heat_flux_reradiation[2:end])
            for name in (:radiation_absorbed, :radiation_emitted, :radiation_back)
                @test all(iszero, x[name])
            end
        end
        if radiation_model === SURFACE_ABSORPTION
            @test x.surface_heat_flux_absorbed ≈ 4e4 .* x.surface_emissivity rtol = 1e-12
        end
        @test x.back_temperature == sol.boundary_T[:bottom]
        @test x.back_heat_flux ≈ h_back .* (T_back_inf .- x.back_temperature) rtol = 1e-12
        # Gas leaves through the top face only.
        @test sol.mass_loss_rate ≈
              sol.boundary_mass_flux[:top] .+ sol.boundary_mass_flux[:bottom] rtol = 1e-12
        @test x.surface_mass_flux == sol.boundary_mass_flux[:top]
        @test sol.mass_loss_rate[end] > 0
        @test x.MLR_gauge == sol.mass_loss_rate
        @test all(0 .< x.surface_emissivity .<= 1)
        @test all(>(0), x.surface_conductivity)
        @test x.live_cells == fill(12, length(sol.t))
        @test isempty(x.deactivation_times)
    end
end

# A solid that absorbs less than it emits (a = 0.6, ε = 0.95), heated by a
# collimated beam that crosses about a third of the column; its gas takes no
# volume, so the cells' absorptivity is the solid's at every state, while on a
# moving mesh its decomposition thins the column. The beam enters at a, the
# surroundings at ε, and the adiabatic back is a mirror.
@testset "outputs: a beam enters at the absorptivity, the surroundings at the emissivity: use_ale = $use_ale" for use_ale in
                                                                                                                  (
    false,
    true,
)
    a, q = 0.6, 5e4
    virgin = SolidComponent(
        :virgin,
        ρ = 600.0,
        φ = 0.3,
        c = 1500.0,
        k = 0.15,
        ε = 0.95,
        absorptivity = a,
        α = 0.5,
        λ = 1e-5,
    )
    gas = GaseousComponent(:pyrgas, M = 0.06, c = 1800.0, k = 0.03)
    rxn = Reaction(:pyro, 1 => 2, A = 1e8, E = 7e4, h = -300e3)
    problem = PyrolysisProblem(
        mesh = uniform_mesh(0.005, 8),
        material = Material(
            name = :wood,
            components = (virgin, gas),
            reactions = (rxn,),
            gas_transport = LumpedTransfer(
                endpoint = LumpedEndpoint(
                    λ = 1e-5,
                    κ = 0.0,
                    max_skeletal_occupancy = 0.001,
                ),
            ),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(q; distribution = Collimated()) +
                      RadiativeBC(T_inf = 300.0) +
                      ConvectiveBC(h = 10.0, T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
            mass = (
                top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
                bottom = ImpermeableBC(),
            ),
        ),
        ξ_initial = [z -> 600.0, z -> 0.0],
        tspan = (0.0, 10.0),
        output_times = collect(0.0:2.0:10.0),
    )
    sol = Integration.solve(problem; radiation_model = RADIATIVE_TRANSFER, use_ale)
    @test sol.retcode === :Success
    x = sol.extras
    @test all(≈(0.95), x.surface_emissivity)
    @test all(iszero, x.surface_heat_flux_absorbed)
    # The beam's entering row and the mirror's are linear in the fluxes with
    # constant coefficients, so the interpolated saved states hold them to
    # round-off.
    @test x.radiation_absorbed ≈
          fill(a * q + 0.95 * STEFAN_BOLTZMANN * 300.0^4, length(sol.t)) rtol = 1e-12
    @test all(>(0), x.radiation_emitted)
    @test all(x.radiation_emitted .< x.radiation_absorbed)
    @test maximum(abs, x.radiation_back) <= 1e-10 * q
    use_ale && @test x.thickness_history[end] < 0.995 * x.thickness_history[1]
    @test x.surface_heat_flux_net ≈ x.surface_heat_flux_conduction rtol = 1e-8
end

# An ablating solid heated at the top: on a moving mesh its cells thin and
# deactivate from the top down.
function _ablating_column(n)
    ρ, c, k = 1000.0, 1000.0, 1.0
    R, E, Tp, T0 = 8.314462618, 1.0e5, 700.0, 300.0
    v = 2.0e-3
    A = v^2 * E * (Tp - T0) * exp(E / (R * Tp)) / (k / (ρ * c) * R * Tp^2)
    mat = Material(
        name = :ablator,
        components = (
            SolidComponent(:solid, ρ = ρ, φ = 0.3, c = c, k = k, λ = 1e-6),
            GaseousComponent(:gas, M = 0.05, c = c, k = 0.02),
        ),
        reactions = (Reaction(:ablate, 1 => 2; A = A, E = E, h = 1.0e6),),
        gas_transport = LumpedTransfer(
            endpoint = LumpedEndpoint(λ = 1e-6, κ = 0.0, max_skeletal_occupancy = 0.001),
        ),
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
        output_times = collect(0.0:0.1:0.8),
    )
end

@testset "solve leaves the caller's mesh unchanged on a moving, deactivating deck" begin
    problem = _ablating_column(12)
    before = deepcopy(problem.mesh)
    sol = Integration.solve(
        problem;
        use_ale = true,
        deactivation = true,
        abstol = 1e-7,
        reltol = 1e-5,
    )
    @test sol.retcode === :Success
    # The solve moved its nodes and deactivated cells.
    @test !isempty(sol.events)
    @test sol.extras.thickness_history[end] < 0.9 * 3e-3
    # The positions, and every topology array the solve's own topology shares.
    @test isequal(problem.mesh.positions, before.positions)
    topology, topology0 = problem.mesh.topology, before.topology
    for name in fieldnames(typeof(topology))
        @test isequal(getfield(topology, name), getfield(topology0, name))
    end
end

# ============================================================================
# A symmetry tag on a line
# ============================================================================

# A 1 cm line of char-forming wood whose gas does not move, heated on top, its
# bottom a symmetry tag or (with `symmetry = ()`) unnamed.
_symmetric_wood_line(symmetry) = PyrolysisProblem(
    mesh = uniform_mesh(0.01, 20),
    material = Material(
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
    ),
    bc_set = BoundaryConditionSet(;
        thermal = (
            top = RadiativeFluxBC(5e4) +
                  RadiativeBC(T_inf = 300.0) +
                  ConvectiveBC(h = 10.0, T_inf = 300.0),
        ),
        symmetry,
    ),
    T_initial = z -> 300.0,
    ξ_initial = [z -> 450.0, z -> 15.0, z -> 0.5],
    tspan = (0.0, 30.0),
)

# A 1 cm slab charring from a hot top, its gas leaving through the top into air
# under lumped transfer and Darcy flow, its bottom a symmetry tag or unnamed.
function _symmetric_gas_line(symmetry)
    virgin = SolidComponent(
        :virgin,
        ρ = 600.0,
        c = (1200.0, 2.0),
        k = (0.15, 1e-4),
        λ = 2e-6,
        ρ_intrinsic = 1400.0,
    )
    char = SolidComponent(
        :char,
        ρ = 150.0,
        c = 900.0,
        k = 0.08,
        λ = 1e-5,
        κ = 1e-11,
        ρ_intrinsic = 1800.0,
    )
    gas = GaseousComponent(:gas, M = 0.03, c = (1000.0, 0.4), k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1006.0, k = 0.026)
    material = Material(
        name = :gas_slab,
        gas_transport = LumpedTransfer(),
        mixing = MaterialMixing(κ = MixingSpec(PARALLEL)),
        components = (virgin, char, gas, air),
        reactions = (
            Reaction(
                :pyro,
                1 => (2, 3);
                A = 5e8,
                E = 1.3e5,
                h = 5e5,
                yields = (0.25, 0.75),
            ),
        ),
        depletion_limiter = DepletionLimiter(threshold = 1.0),
    )
    L = 0.01
    return PyrolysisProblem(
        mesh = stretched_mesh(L, 8, 1.15),
        material = material,
        bc_set = BoundaryConditionSet(;
            thermal = (
                top = ConvectiveBC(h = 15.0, T_inf = 300.0, blowing = CouetteFilm()) +
                      RadiativeFluxBC(3e4),
            ),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 1e5, T = 300.0, mole_fractions = (air = 1.0,)),
                ),
            ),
            symmetry,
        ),
        T_initial = z -> 500.0 + 3e4 * z,
        ξ_initial = [
            z -> 600.0 * (1 - 0.6 * max(0.0, z / L - 0.4) / 0.6),
            z -> 150.0 * max(0.0, z / L - 0.4) / 0.6,
            z -> 0.3 + 40.0 * z,
            z -> 0.5 - 20.0 * z,
        ],
        tspan = (0.0, 10.0),
    )
end

# Every value a solution holds, by path: numbers, symbols and arrays of them
# are leaves; dictionaries, named tuples, other arrays and records are walked.
# The problem, its residual definition and the integrator's own solution hold
# the declarations, which differ by the tag's name; `solve_time` is a wall
# time.
function _solution_leaves(sol)
    out = Pair{String,Any}[]
    for f in fieldnames(typeof(sol))
        f in (:problem, :definition, :raw_solution, :solve_time) && continue
        _leaves!(out, String(f), getfield(sol, f))
    end
    return out
end
function _leaves!(out, path, x)
    if x isa Union{Number,Symbol,AbstractString,Nothing} ||
       x isa AbstractArray{<:Union{Number,Symbol}}
        push!(out, path => x)
    elseif x isa AbstractDict
        for k in sort!(collect(keys(x)))
            _leaves!(out, "$path[$k]", x[k])
        end
    elseif x isa Union{NamedTuple,AbstractArray}
        for k in keys(x)
            _leaves!(out, "$path[$k]", x[k])
        end
    elseif !(x isa IO)
        for f in fieldnames(typeof(x))
            _leaves!(out, "$path.$f", getfield(x, f))
        end
    end
    return out
end

# A line fits no gradient, so its symmetry tag is an adiabatic, impermeable
# tag like an unnamed one: the two solutions are equal in every field.
function _line_symmetry(build, energy, options)
    sym = Integration.solve(build((:bottom,)); energy_state = energy, options...)
    plain = Integration.solve(build(()); energy_state = energy, options...)
    @test sym.retcode === :Success
    a, b = _solution_leaves(sym), _solution_leaves(plain)
    @test first.(a) == first.(b)
    differ = [name for ((name, x), (_, y)) in zip(a, b) if !(x == y || isequal(x, y))]
    @test isempty(differ)
end

@testset "a symmetry tag on a line is an unnamed tag: $(name), $(motion), $(energy) form" for (
        name,
        build,
    ) in (
        ("no gas transport", _symmetric_wood_line),
        ("gas transport", _symmetric_gas_line),
    ),
    (motion, options) in (("fixed", (;)), ("moving", (; use_ale = true))),
    energy in (:temperature, :enthalpy)

    _line_symmetry(build, energy, options)
end
