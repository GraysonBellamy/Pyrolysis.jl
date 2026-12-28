# A thin ramp-heated gasifying sample starts at exact vacuum, so its gas begins
# below the pressure budget. Trace production must pass through that range
# without a step-count explosion.
using Test, Pyrolysis
using Pyrolysis.Integration: setup, integrate, DomainCheck
using Pyrolysis.States: mass_index, position_index

virgin = SolidComponent(:virgin; ρ = 1190.0, φ = 0.3, c = 1500.0, k = 0.20, λ = 1e-6)
gas = GaseousComponent(:MMA; M = 0.100, c = 1500.0, k = 0.02)
decomp = Reaction(:pyrolysis, :virgin => :MMA; A = 8.5e12, E = 188e3, h = 870e3)
pmma = Material(
    gas_transport = LumpedTransfer(
        endpoint = LumpedEndpoint(λ = 1e-6, κ = 0.0, max_skeletal_occupancy = 0.001),
    ),
    name = :PMMA,
    components = (virgin, gas),
    reactions = (decomp,),
)

mesh = uniform_mesh(1e-4, 10)                  # 0.1 mm, 10 cells

heating = t -> 300.0 + t / 6                          # 10 K/min
bc_set = BoundaryConditionSet(
    thermal = (top = DirichletThermalBC(heating), bottom = DirichletThermalBC(heating)),
    mass = (top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)), bottom = ImpermeableBC()),
)

problem =
    PyrolysisProblem(mesh = mesh, material = pmma, bc_set = bc_set, tspan = (0.0, 2400.0))



@testset "vacuum trace production stays resolved ($energy)" for energy in
                                                                (:temperature, :enthalpy)
    tight=solve(
        problem;
        energy_state = energy,
        pressure_tolerance = 1e-5,
        reltol = 1e-10,
        abstol = 1e-12,
        maxiters = 20000,
        saveat = 20.0,
    )
    @test completed(tight)
    for ptol in (1.0, 0.1, 0.01)
        sol=solve(
            problem;
            energy_state = energy,
            pressure_tolerance = ptol,
            reltol = 1e-8,
            abstol = 1e-10,
            maxiters = 10000,
            saveat = 20.0,
        )
        @test completed(sol)
        @test sol.statistics.accepted<5000
        completed(sol) && completed(tight) || continue
        @test maximum(abs.(sol.T .- tight.T))<0.001
        @test maximum(abs.(sol.extras.total_mass .- tight.extras.total_mass))<1e-6*0.119
        @test maximum(abs.(sol.gas.pressure .- tight.gas.pressure))<20ptol
    end
end

# A gas mass may lie below zero by its tolerance, and beside a vacuum nothing
# brings it back: its pressure falls as the cell heats or its pores close, and
# where one side is hotter gas crosses to it, so that the colder cells lose more.
# None of it is a step's error, and the solve goes on through all three. Every
# gas mass starts at 0.98 of its tolerance below zero, with nothing that makes gas.
@testset "a negative gas mass within its tolerance stays admissible" begin
    ramp(rate) = DirichletThermalBC(t -> 300.0 + rate * t)
    # The dense solid the pores close on: the porosity falls from 0.3 to 0.1.
    dense = SolidComponent(:dense; ρ = 1190.0, φ = 0.1, c = 1500.0, k = 0.20, λ = 1e-6)
    decks = (
        ("heated on both sides", 1.0, 0.0),
        ("heated on one side", 0.0, 0.0),
        ("closing pores", 1.0, 0.02),
    )
    @testset "$name ($energy)" for (name, bottom, A) in decks,
        energy in (:temperature, :enthalpy)

        inert = Material(
            gas_transport = pmma.gas_transport,
            name = :PMMA,
            components = (virgin, dense, gas),
            reactions = (Reaction(:closing, :virgin => :dense; A, E = 0.0, h = 0.0),),
        )
        slab = PyrolysisProblem(
            mesh = mesh,
            material = inert,
            bc_set = BoundaryConditionSet(
                thermal = (top = ramp(1.0), bottom = ramp(bottom)),
                mass = bc_set.mass,
            ),
            tspan = (0.0, 300.0),
        )
        cp = setup(slab; energy_state = energy, reltol = 1e-8, abstol = 1e-10)
        rows = [mass_index(cp.def.layout, i, 3) for i = 1:10]
        u0 = copy(cp.u0)
        u0[rows] .= -0.98 .* cp.abstol[rows]
        sol = integrate(cp; u0, maxiters = 2000)
        @test completed(sol)
        @test sol.statistics.accepted < 500
        @test sum(sol.m[3, :, end]) ≈ sum(sol.m[3, :, 1]) rtol = 1e-9
        # Past the tolerance the domain test still refuses, and names the gas.
        check = DomainCheck(cp)
        u0[rows] .= -1.5 .* cp.abstol[rows]
        @test check(u0, nothing, 0.0)
        @test check.monitor.outcome === :negative_gas_pressure
    end
end

# A slab at rest at 300 K whose top gives off gas at a prescribed rate it does not
# hold, 1e-9 kg/(m² s) against tolerances that sum to 1.2e-9 kg/m². The deficit
# grows by the outflow and not by an error, and stops at the tolerances whatever
# the relative one lets a step add.
_drained(flux, tspan) = PyrolysisProblem(
    mesh = mesh,
    material = Material(
        gas_transport = pmma.gas_transport,
        name = :PMMA,
        components = (virgin, gas),
        reactions = (),
    ),
    bc_set = BoundaryConditionSet(
        thermal = (top = DirichletThermalBC(300.0), bottom = DirichletThermalBC(300.0)),
        mass = (top = MassFluxBC(fluxes = (MMA = flux,)), bottom = ImpermeableBC()),
    ),
    tspan = tspan,
)
@testset "a prescribed outflow without gas ends by name, reltol $reltol" for reltol in
                                                                             (1e-2, 1e-3)
    cp = setup(_drained(1e-9, (0.0, 60.0)); reltol)
    sol = integrate(cp; maxiters = 5000)
    @test !succeeded(sol)
    @test sol.outcome === :negative_gas_pressure
    allowed = sum(cp.abstol[mass_index(cp.def.layout, i, 2)] for i = 1:10)
    @test -sum(sol.m[2, :, end]) <= allowed * (1 + 1e-12)
end

# The outermost cell, spent, merges into the one below it at the end of a step that
# itself takes gas from the slab: the receiver then holds both cells' deficits,
# past the tolerance of one, and the mesh more than at the step's start. The
# transfer adds nothing to the deficit, and the solve goes on.
@testset "a merge passes on the step that lowered the gas" begin
    step = 1e-3
    cp = setup(
        _drained(4e-12, (0.0, step));
        use_ale = true,
        deactivation = true,
        reltol = 1e-8,
        abstol = 1e-10,
    )
    layout = cp.def.layout
    rows = [mass_index(layout, i, 2) for i = 1:10]
    # The top cell at half its threshold, its thickness with its solid.
    left = 0.5 * cp.deactivation.threshold
    u0 = copy(cp.u0)
    u0[mass_index(layout, 10, 1)] *= left
    z, top = position_index(layout, 10), position_index(layout, 11)
    u0[top] = u0[z] + left * (u0[top] - u0[z])
    u0[rows] .= -0.998 .* cp.abstol[rows]
    u0[rows[10]] *= left
    sol = integrate(cp; u0, dt = step)
    @test completed(sol)
    @test length(sol.events) == 1
    # What the event merged, saved before it.
    merged = sol.raw_solution.u[end][rows]
    @test merged[9] + merged[10] < -cp.abstol[rows[9]]
    @test sum(merged) < sum(u0[rows]) * (1 + cp.reltol)
end

# FBDF reuses its Jacobian and iterates Newton on each step, so this start, with
# its gas below the pressure budget, is where its stopping test has to hold.
@testset "vacuum trace production under FBDF ($energy)" for energy in
                                                            (:temperature, :enthalpy)
    sol=solve(
        problem;
        energy_state = energy,
        integrator_policy = fbdf_policy(StructuredKLU()),
        pressure_tolerance = 1.0,
        reltol = 1e-8,
        abstol = 1e-10,
        maxiters = 10000,
        saveat = 20.0,
    )
    @test completed(sol)
    @test sol.statistics.accepted<1000
    @test sol.statistics.nonlinear_failures<50
end

# The same start under dusty-gas transport with two product gases. Stages of
# early steps reach pore states far from the accepted ones, where a face's
# transport solve has no qualified root; each such step is rejected and
# retried, so the start completes.
@testset "dusty-gas trace production from vacuum" begin
    products = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 8.5e12,
        E = 188e3,
        h = 870e3,
        yields = (0.7, 0.3),
    )
    dusty = Material(
        gas_transport = DustyGas(
            tortuosity = 2.0,
            D_ref = 2e-5,
            T_ref = 300.0,
            P_ref = 1e5,
            pore_diameter = 1e-6,
            endpoint = DustyEndpoint(
                pore_diameter = 1e-6,
                permeability = 0.0,
                max_skeletal_occupancy = 0.001,
            ),
        ),
        name = :PMMA,
        components = (virgin, gas, GaseousComponent(:CO2; M = 0.044, c = 1000.0, k = 0.02)),
        reactions = (products,),
    )
    vacuum = PyrolysisProblem(
        mesh = mesh,
        material = dusty,
        bc_set = bc_set,
        tspan = (0.0, 2400.0),
    )
    solutions = map((1.0, 0.01)) do ptol
        solve(
            vacuum;
            pressure_tolerance = ptol,
            reltol = 1e-8,
            abstol = 1e-10,
            maxiters = 10000,
            saveat = 20.0,
        )
    end
    @test all(completed, solutions)
    if all(completed, solutions)
        loose, tight = solutions
        @test maximum(abs.(loose.T .- tight.T))<0.001
        @test maximum(abs.(loose.gas.pressure .- tight.gas.pressure))<20
    end
end
