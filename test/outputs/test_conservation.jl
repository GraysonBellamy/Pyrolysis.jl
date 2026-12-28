using Test
using StaticArrays
using ForwardDiff
using Pyrolysis
using Pyrolysis.Materials: DepletionLimiter, R_GAS
using Pyrolysis.Outputs
using Pyrolysis.Outputs: _extension
using Pyrolysis.Integration
using Pyrolysis.Integration: setup, integrate
using Pyrolysis.Integration: _StageTag, _recorded_rates!, _recorded_slopes!
using Pyrolysis.Assembly: residual!, buffers, ResidualWorkspace
using Pyrolysis.Meshes: n_cells, n_nodes
using Pyrolysis.States:
    radiation_index, radiation_rows, area_index, lateral_rate_index, velocity_index
using OrdinaryDiffEq: DiscreteCallback
using Logging

# The char-layer column of V-CPL-06 with a reaction heat (the energy-ledger
# test's lumped wall deck): a reactive band low in a hot, gas-permeable matrix
# gasifies, and the gas diffuses up through the hot layer to leave through a
# film at the top, carrying its enthalpy out into `reservoir`.
function _column(
    n;
    top = ConvectiveBC(h = 1000.0, T_inf = 900.0),
    reservoir = GasReservoir(P = 0.0, T = 300.0),
    t_end = 20.0,
    every = 2.0,
)
    L = 0.01
    matrix = SolidComponent(
        :matrix,
        ρ = 2000.0,
        c = (800.0, 0.4),
        k = 1.0,
        λ = 1e-4,
        ρ_intrinsic = 2600.0,
    )
    fuel = SolidComponent(
        :fuel,
        ρ = 2000.0,
        c = 1000.0,
        k = 1.0,
        λ = 1e-4,
        ρ_intrinsic = 2600.0,
    )
    gas = GaseousComponent(:gas, M = 0.05, c = (900.0, 0.3), k = 0.02)
    rxn = Reaction(:gasify, 2 => 3; A = 9.3e3, E = 8.0e4, h = 3e5)
    mat = Material(name = :column, components = (matrix, fuel, gas), reactions = (rxn,))
    band(z) = 100.0 * exp(-((z / L - 0.3) / 0.08)^2)
    return PyrolysisProblem(
        mesh = uniform_mesh(L, n),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (top = top, bottom = ConvectiveBC(h = 1000.0, T_inf = 300.0)),
            mass = (top = AmbientGasBC(reservoir), bottom = ImpermeableBC()),
        ),
        T_initial = z -> 550.0 + 3e4 * z,
        ξ_initial = [z -> 400.0, band, z -> 0.05],
        tspan = (0.0, t_end),
        output_times = collect(0.0:every:t_end),
    )
end

# The ablating solid of the deactivation tests: its cells deactivate at the
# heated top, each event venting the dead cell's gas.
function _ablator(n; L = 3e-3, t_end = 0.8)
    ρ, c, k = 1000.0, 1000.0, 1.0
    R, E, Tp, T0 = 8.314462618, 1.0e5, 700.0, 300.0
    v = 2.0e-3
    A = v^2 * E * (Tp - T0) * exp(E / (R * Tp)) / (k / (ρ * c) * R * Tp^2)
    solid = SolidComponent(:solid, φ = 0.05, ρ = ρ, c = c, k = k, λ = 1e-6)
    gas = GaseousComponent(:gas, M = 0.05, c = c, k = 0.02)
    mat = Material(
        name = :ablator,
        components = (solid, gas),
        reactions = (Reaction(:ablate, 1 => 2; A = A, E = E, h = 1.0e6),),
    )
    return PyrolysisProblem(
        mesh = uniform_mesh(L, n),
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
        tspan = (0.0, t_end),
        output_times = collect(0.0:0.05:t_end),
    )
end

const _TOL = (abstol = 1e-8, reltol = 1e-6)

_digest(sol) = hash((sol.T, sol.m, sol.z, sol.t, [e.t for e in sol.events], sol.statistics))

# The energy ledger gate's per-step closure: the trapezoid of the ledger rates
# over the accepted steps, from a read-only observer in the solve's own
# workspace, against the live inventories at the first and last steps.
function _per_step_trapezoid(problem; energy_state)
    cp = setup(problem; energy_state, _TOL...)
    def, ws = cp.def, cp.ws
    ext = _extension(def)
    du = zeros(length(cp.u0))
    acc, prev, last_t = zeros(2), zeros(2), Ref(0.0)
    residual!(du, cp.u0, def, 0.0, ws)
    ds, c = buffers(ws, def, Float64)
    prev .= ledger_rates(def, c, ds)
    first_node = collect(live_inventories(def, ext, ds, cp.u0))
    last_node = copy(first_node)
    step = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> begin
            t = integrator.t
            residual!(du, integrator.u, def, t, ws)
            ds, c = buffers(ws, def, Float64)
            cur = collect(ledger_rates(def, c, ds))
            acc .+= 0.5 .* (prev .+ cur) .* (t - last_t[])
            prev .= cur
            last_t[] = t
            last_node .= live_inventories(def, ext, ds, integrator.u)
            return nothing
        end;
        save_positions = (false, false),
    )
    integrate(cp; callback = step)
    ΔE, ΔM = last_node .- first_node
    return (; energy = ΔE - acc[1], mass = ΔM + acc[2], inflow = acc[1], ΔE)
end

# An ablating column heated at its top: it decomposes to a gas that takes no
# volume, so each cell empties, and the last one's inventories leave the live
# region at the event that finds no cell left.
function _burning_out(n; L = 1e-3, t_end = 20.0)
    ρ, c, k = 1000.0, 1000.0, 1.0
    R, E, Tp, T0 = 8.314462618, 1.0e5, 700.0, 300.0
    v = 2.0e-3
    A = v^2 * E * (Tp - T0) * exp(E / (R * Tp)) / (k / (ρ * c) * R * Tp^2)
    solid = SolidComponent(:solid; ρ, c, k, λ = 1e-6, φ = 0.05)
    gas = GaseousComponent(:gas, M = 0.05, c = c, k = 0.02)
    return PyrolysisProblem(
        mesh = uniform_mesh(L, n),
        material = Material(
            name = :ablator,
            components = (solid, gas),
            reactions = (Reaction(:ablate, 1 => 2; A, E, h = 1.0e6),),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(2.8e6), bottom = AdiabaticBC()),
            mass = (
                top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = z -> T0 + 1e5 * z,
        ξ_initial = [z -> ρ, z -> 0.0],
        tspan = (0.0, t_end),
        output_times = collect(0.0:0.05:t_end),
    )
end

# The recorder reads the live region's rates and inventories at the last step,
# where no cell is live: the ledgers close on the inventories the last event
# lost.
@testset "the recorder follows a column to its burnout: moving = $(moving)" for moving in (
    true,
    false,
)
    rec = ConservationRecorder()
    sol = Integration.solve(
        _burning_out(4);
        use_ale = moving,
        deactivation = true,
        callback = rec,
        abstol = 1e-8,
        reltol = 1e-6,
        pressure_tolerance = 1e-3,
    )
    @test sol.outcome === :burned_out
    @test rec.steps == sol.statistics.accepted
    audit = conservation_audit(sol, rec)
    @test audit.mass.final == 0 && audit.energy.final == 0
    @test audit.mass.lost > 0
    @test abs(audit.mass.relative) <= 1e-6
    @test abs(audit.energy.relative) <= 1e-6
    gas = gas_species_audit(sol, rec).species.gas
    @test gas.final == 0
    @test abs(gas.relative) <= 1e-6
end

@testset "the recorder on the gasifying column: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    problem = _column(20)
    rec = ConservationRecorder()
    sol = Integration.solve(problem; energy_state = energy, callback = rec, _TOL...)
    @test sol.retcode === :Success
    # Read-only: the trajectory of a solve without it.
    @test _digest(sol) ==
          _digest(Integration.solve(problem; energy_state = energy, _TOL...))
    @test rec.steps == sol.statistics.accepted
    audit = conservation_audit(sol, rec)
    @test audit.method === :recorder
    @test audit.mass.lost == 0 && audit.energy.lost == 0
    # The gas leaving at the top carries enthalpy out: the terms are not small.
    @test audit.mass.inflow < 0
    trapezoid = _per_step_trapezoid(problem; energy_state = energy)
    @info "column ($energy): recorder vs per-step trapezoid" audit.energy audit.mass trapezoid
    @test audit.energy.change ≈ trapezoid.ΔE rtol = 1e-12
    @test abs(audit.energy.inflow - trapezoid.inflow) <= 2 * abs(trapezoid.energy)
    @test abs(audit.energy.relative) <= 1e-6
    # The mass changes by a thousandth of the inventory: the defect is at the
    # integrator's tolerance on the inventory.
    @test abs(audit.mass.defect) <= 1e-8 * audit.mass.initial

    # Without a recorder, the trapezoid over the saved states of rates the
    # test evaluates itself.
    cp = setup(problem; energy_state = energy, _TOL...)
    def, ws = cp.def, cp.ws
    du = zeros(length(cp.u0))
    rates = map(zip(sol.t, sol.raw_solution.u)) do (t, u)
        residual!(du, u, def, t, ws)
        collect(
            ledger_rates(def, buffers(ws, def, Float64)[2], buffers(ws, def, Float64)[1]),
        )
    end
    inflow = sum(
        (rates[k-1][1] + rates[k][1]) * (sol.t[k] - sol.t[k-1]) / 2 for k = 2:length(sol.t)
    )
    outflow = sum(
        (rates[k-1][2] + rates[k][2]) * (sol.t[k] - sol.t[k-1]) / 2 for k = 2:length(sol.t)
    )
    saved = conservation_audit(sol)
    @test saved.method === :trapezoid
    @test saved.energy.inflow ≈ inflow rtol = 1e-12
    @test saved.mass.inflow ≈ -outflow rtol = 1e-12
    @test saved.energy.change ≈ audit.energy.change rtol = 1e-12
    # The saving interval's error is the trapezoid's, far above the recorder's.
    @test abs(saved.energy.relative) > abs(audit.energy.relative)
end

# The recorder differentiates its rates along a step's stage increments, which
# have either sign. The reservoir stands at the pressure of the gas in the cell
# beside it, so the flux through the open face is exactly zero while its
# derivatives are not.
@testset "a boundary flux of exactly zero adds no slope to the recorded escape and ingress" begin
    n, gas = 6, 3
    beside(P) = setup(
        _column(
            n;
            reservoir = GasReservoir(P = P, T = 900.0, mole_fractions = (gas = 1.0,)),
        );
        energy_state = :enthalpy,
        _TOL...,
    )
    D = ForwardDiff.Dual{_StageTag,Float64,2}
    # The slopes along two increments in proportion to the state, by row: the
    # live region's enthalpy rate, its mass outflow, then the gas's production,
    # escape and ingress. With them the gas flux through the top face and the
    # pressure in the cell beneath it.
    function slopes(cp, s)
        G = zeros(5, 2)
        ks = [s .* cp.u0, -2s .* cp.u0]
        _recorded_slopes!(G, cp.u0, 0.0, ks, cp.def, cp.ws, (gas,), Val(2))
        ds, c = buffers(cp.ws, cp.def, D)
        return (; G, flux = c.F_mass[gas, n+1], P = ForwardDiff.value(ds.p[gas, n]))
    end
    cp = beside(slopes(beside(1.0), 1e-3).P)
    rising, falling = slopes(cp, 1e-3), slopes(cp, -1e-3)
    for r in (rising, falling)
        @test ForwardDiff.value(r.flux) == 0
        @test all(!iszero, ForwardDiff.partials(r.flux))
        # The outflow takes the flux whole, the escape and the ingress none of it.
        @test all(!iszero, r.G[2, :])
        @test all(iszero, r.G[4:5, :])
    end
    # The slopes are linear in the increments.
    @test rising.G == -falling.G

    # The same for a flux that is a zero of either sign.
    _, c = buffers(cp.ws, cp.def, D)
    for zero_flux in (0.0, -0.0), slope in (1.0, -1.0)
        c.F_mass[gas, n+1] = D(zero_flux, ForwardDiff.Partials((slope, -2slope)))
        R = _recorded_rates!(Vector{D}(undef, 5), cp.def, cp.ws, (gas,))
        @test !iszero(R[2])
        @test all(iszero, R[4:5])
    end
end

# A failure only the recorder meets: the column's heated top whose flux raises
# a transport failure in a narrow window about the first Gauss–Legendre node
# (0.113 of the step) of two fixed steps. The integrator's own evaluations stay
# outside it: the stages at 0, 0.41, 0.43, 0.64, 0.98 and 1 of the step under
# Rodas5P, at 0, 0.33, 0.5, 0.62, 0.85 and 1 under KenCarp4, the step's end
# under FBDF, and the difference in time beside a stage. The recorder reads the
# interpolant there in the temperature form, and under FBDF in both forms.
const _STEP = 2.0^-6
const _FAILING_STEPS = (2, 5)
_failing_window(t) =
    any(k -> abs(t - (k + (1 - sqrt(3 / 5)) / 2) * _STEP) < 0.02 * _STEP, _FAILING_STEPS)
_failing_flux(t) =
    _failing_window(t) ?
    throw(Pyrolysis.Physics.TransportFailure(:recorder_test, "flux at t = $t")) : 2e4

@testset "a transport failure at a point the recorder reads leaves the ledger unknown: $(name), $(energy) form" for (
    name,
    policy,
    energy,
) in (
    ("Rodas5P", rodas5p_policy(), :temperature),
    ("KenCarp4", kencarp4_policy(), :temperature),
    ("FBDF", fbdf_policy(), :temperature),
    ("FBDF", fbdf_policy(), :enthalpy),
)
    options = (;
        energy_state = energy,
        integrator_policy = policy,
        adaptive = false,
        dt = _STEP,
        _TOL...,
    )
    problem = _column(10; top = HeatFluxBC(_failing_flux), t_end = 8 * _STEP, every = _STEP)
    plain = Integration.solve(problem; options...)
    @test plain.retcode === :Success
    @test plain.statistics.transport_rejections == 0
    # Before the first failing step the ledger closes.
    known = ConservationRecorder()
    short = _column(10; top = HeatFluxBC(_failing_flux), t_end = 2 * _STEP, every = _STEP)
    @test_logs min_level = Logging.Warn Integration.solve(
        short;
        options...,
        callback = known,
    )
    @test known.steps == 2
    @test isfinite(known.energy_inflow) && isfinite(known.mass_outflow)
    @test all(isfinite, known.species_production) && all(isfinite, known.species_escape)
    # One warning, naming the start of the first failing step.
    rec = ConservationRecorder()
    warning =
        (:warn, r"conservation ledger is unknown from t = 0\.03125 on: .*recorder_test")
    sol = @test_logs warning min_level = Logging.Warn Integration.solve(
        problem;
        options...,
        callback = rec,
    )
    @test sol.retcode === :Success
    @test _digest(sol) == _digest(plain)
    @test rec.steps == sol.statistics.accepted == 8
    @test isnan(rec.energy_inflow) && isnan(rec.mass_outflow)
    @test all(isnan, rec.species_production)
    @test all(isnan, rec.species_escape)
    @test all(isfinite, rec.final) && all(isfinite, rec.species_final)
    audit = conservation_audit(sol, rec)
    @test audit.method === :recorder
    @test isfinite(audit.energy.change) && isfinite(audit.mass.change)
    @test isnan(audit.energy.defect) && isnan(audit.mass.defect)
    # Passed to a solve again, the recorder starts over: known, and warning again.
    @test_logs warning min_level = Logging.Warn Integration.solve(
        problem;
        options...,
        callback = rec,
    )
    @test isnan(rec.energy_inflow) && rec.steps == 8
    @test_logs min_level = Logging.Warn Integration.solve(short; options..., callback = rec)
    @test isfinite(rec.energy_inflow) && rec.steps == 2
end

# On a fixed mesh an event vents the dead cell's gas and its enthalpy; on a
# moving one the receiver keeps them.
@testset "the recorder across deactivation events: $(moving ? "moving" : "fixed") mesh, $(energy) form" for moving in
                                                                                                            (
        true,
        false,
    ),
    energy in (:temperature, :enthalpy)

    problem = _ablator(12)
    options = (; energy_state = energy, use_ale = moving, deactivation = true)
    audits = map(((1e-6, 1e-8), (1e-8, 1e-10))) do (reltol, abstol)
        rec = ConservationRecorder()
        sol = Integration.solve(
            problem;
            callback = (rec,),
            options...,
            reltol,
            abstol,
            pressure_tolerance = 1e6*reltol,
        )
        @test sol.retcode === :Success
        @test length(sol.events) >= 3
        return conservation_audit(sol, rec), sol, rec
    end
    (coarse, _, _), (fine, sol, rec) = audits
    @test rec.steps == sol.statistics.accepted
    @test _digest(sol) == _digest(
        Integration.solve(
            problem;
            options...,
            reltol = 1e-8,
            abstol = 1e-10,
            pressure_tolerance = 0.01,
        ),
    )
    @info "ablator ($(moving ? "moving" : "fixed"), $energy): recorder across events" coarse.mass coarse.energy fine.mass fine.energy
    # The events' terms are the events' records.
    @test fine.mass.lost == sum(sum(e.lost_mass) for e in sol.events)
    @test fine.energy.lost == sum(e.lost_enthalpy + e.regularization for e in sol.events)
    if energy === :enthalpy
        # The inventories are linear in the state and the recorder takes the
        # method's own quadrature of their rates: the ledgers close to
        # round-off at either tolerance.
        for audit in (coarse, fine)
            @test abs(audit.mass.relative) <= 1e-12
            @test abs(audit.energy.relative) <= 1e-12
        end
    else
        # The defect is the integrator's error: it falls with the tolerance.
        @test abs(fine.mass.defect) < abs(coarse.mass.defect) / 10
        @test abs(fine.energy.defect) < abs(coarse.energy.defect) / 10
    end
    @test abs(fine.mass.relative) <= 1e-7
    @test abs(fine.energy.relative) <= 1e-6
    if moving
        @test fine.mass.lost == 0
    else
        # The vented gas and its enthalpy close the ledger; without them it
        # would be off by them.
        @test fine.mass.lost > 0
        @test abs(fine.mass.defect) < 1e-3 * fine.mass.lost
        @test abs(fine.energy.defect) < 1e-2 * abs(fine.energy.lost)
    end
    # The recorder ends where the solve ends, after the last event.
    @test fine.mass.final ≈ sol.extras.live_mass[end] rtol = 1e-12
end

# A decomposing slab whose char is permeable and whose cross section shrinks
# with the conversion: the reaction raises the pore pressure, and the gas
# vents through a pressure condition at the heated top while the face area
# falls.
function _shrinking_vent(n)
    virgin = SolidComponent(
        :virgin,
        ρ = 1100.0,
        c = (900.0, 1.5),
        k = (0.2, 2e-4),
        λ = 3e-6,
        ρ_intrinsic = 1400.0,
    )
    char = SolidComponent(
        :char,
        ρ = 300.0,
        c = 700.0,
        k = 0.1,
        λ = 3e-5,
        κ = 1e-11,
        ρ_intrinsic = 1800.0,
    )
    gas = GaseousComponent(:gas, M = 0.03, c = 1100.0, k = 0.03)
    mat = Material(
        name = :shrinking_vent,
        mixing = MaterialMixing(κ = PARALLEL),
        components = (virgin, char, gas),
        reactions = (
            Reaction(:pyro, 1 => (2, 3); A = 5e9, E = 1.4e5, h = 8e5, yields = (0.3, 0.7)),
        ),
        depletion_limiter = DepletionLimiter(threshold = 1.0),
        lateral_shrinkage_law = χ -> 1 - 0.3χ,
    )
    return PyrolysisProblem(
        mesh = uniform_mesh(0.01, n),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = HeatFluxBC(3e4) + ConvectiveBC(h = 15.0, T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (gas = 1.0,)),
                ),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = z -> 500.0 + 3e4 * z,
        ξ_initial = [z -> 1100.0 * (1 - 30z), z -> 300.0 * 30z, z -> 0.3],
        tspan = (0.0, 10.0),
        output_times = collect(0.0:1.0:10.0),
    )
end

@testset "the recorder on a venting column whose cross section shrinks: $(energy) form" for energy in
                                                                                            (
    :temperature,
    :enthalpy,
)
    rec = ConservationRecorder()
    sol = Integration.solve(
        _shrinking_vent(12);
        energy_state = energy,
        use_ale = true,
        callback = rec,
        reltol = 1e-8,
        abstol = 1e-10,
    )
    @test sol.retcode === :Success
    @test rec.steps == sol.statistics.accepted
    A = sol.extras.cross_section_area_history
    @test A[end] < 0.99 * A[1]
    audit = conservation_audit(sol, rec)
    @test audit.mass.inflow < 0
    @test abs(audit.mass.relative) <= 1e-7
    @test abs(audit.energy.relative) <= 1e-6
    # The outflow is integrated at the face's current area: taken at the
    # initial one it would be off by a share of the area's fall, far above
    # the defect.
    @test abs(audit.mass.inflow) * (1 - A[end] / A[1]) > 1e3 * abs(audit.mass.defect)
end

# Wood charring under a cone flux, its pores open to an air reservoir through a
# species film, on a receding mesh over a sealed back face, its cross section
# shrinking by `lateral_shrinkage_law` when one is given and its wood and char
# absorbing in depth with the coefficients `absorption`: the column loses mass
# through the top face alone, so the mass-loss rate at every saved state is the
# rate of the saved total mass.
function _charring_column(; lateral_shrinkage_law = nothing, absorption = (0.0, 0.0))
    wood = SolidComponent(
        :wood;
        ρ = 500.0,
        c = 1500.0,
        k = 0.2,
        ε = 0.85,
        α = absorption[1],
        λ = 1e-6,
        κ = 1e-14,
        ρ_intrinsic = 1500.0,
    )
    char = SolidComponent(
        :char;
        ρ = 100.0,
        c = 1000.0,
        k = 0.5,
        ε = 0.9,
        α = absorption[2],
        λ = 1e-5,
        κ = 1e-12,
        ρ_intrinsic = 1900.0,
    )
    volatiles = GaseousComponent(:volatiles; M = 0.03, c = 1500.0, k = 0.03)
    air = GaseousComponent(:AIR; M = 0.02897, c = 1100.0, k = 0.03)
    rxn =
        Reaction(:pyrolysis, 1 => (2, 3); A = 1e8, E = 1.3e5, h = 2e5, yields = (0.2, 0.8))
    mat = Material(;
        name = :charring,
        components = (wood, char, volatiles, air),
        reactions = (rxn,),
        lateral_shrinkage_law,
    )
    ξ_air = background_gas_concentration(mat, :AIR, (500.0, 0.0, 0.0, 0.0), 300.0)
    reservoir = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (AIR = 1.0,))
    # The film g = ρ_air h_m at h_m = 0.05 m/s.
    film = MassTransferFilm(0.05 * 101325.0 * 0.02897 / (R_GAS * 300.0))
    return PyrolysisProblem(
        mesh = uniform_mesh(0.01, 16),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(5e4) +
                      RadiativeBC(T_inf = 300.0) +
                      ConvectiveBC(h = 10.0, T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
            mass = (top = AmbientGasBC(reservoir; film), bottom = ImpermeableBC()),
        ),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 500.0, z -> 0.0, z -> 0.0, z -> ξ_air],
        tspan = (0.0, 300.0),
        output_times = collect(0.0:0.25:300.0),
    )
end

# KenCarp4's interpolant is the Hermite of a step's ends and their derivatives:
# the derivative it re-evaluates at the accepted state carries the stage
# solve's residual in the pore gas's fast modes, and its derivatives vanish on
# the algebraic rows, the cross section among them, which sets the pore volume.
# A long step spreads both into the saved states between its ends. The saved
# states and the recorder start from the method's own derivative there and take
# their algebraic rows from their constraints. The rate of the saved mass is
# its central difference and its integral the trapezoid over the saved states,
# both sampling errors that depend on the saving interval; the recorder's
# defect does not.
@testset "the mass-loss rate is the rate of the saved mass on a receding gas column: $(name), $(shrinking ? "shrinking" : "fixed") cross section" for (
        name,
        policy,
    ) in (
        ("KenCarp4", kencarp4_policy()),
        ("Rodas5P", rodas5p_policy()),
    ),
    shrinking in (false, true)

    law = shrinking ? (χ -> 1 - 0.3χ) : nothing
    rec = ConservationRecorder()
    sol = Integration.solve(
        _charring_column(; lateral_shrinkage_law = law);
        use_ale = true,
        integrator_policy = policy,
        callback = rec,
        _TOL...,
    )
    @test sol.retcode === :Success
    t, M, gauge = sol.t, sol.extras.total_mass, sol.extras.MLR_gauge
    rate = [(M[k-1] - M[k+1]) / (t[k+1] - t[k-1]) for k = 2:(length(t)-1)]
    worst = maximum(abs, gauge[2:(end-1)] .- rate) / maximum(rate)
    lost = sum((gauge[k] + gauge[k+1]) * (t[k+1] - t[k]) / 2 for k = 1:(length(t)-1))
    drift = lost / (M[1] - M[end]) - 1
    audit = conservation_audit(sol, rec)
    @info "charring column ($name, shrinking = $shrinking): gauge against the saved mass" worst drift audit.mass.relative
    @test worst <= 1e-3
    @test abs(drift) <= 3e-5
    @test abs(audit.mass.relative) <= 1e-5
end

# The shrinking column absorbing in depth under KenCarp4: the saved states hold
# every algebraic row, the radiation rows among them, whose optical depths
# read the concentrations at the cross section the state's history gives, so
# that row takes its value before them.
@testset "the saved states hold their algebraic rows on a shrinking, absorbing column" begin
    problem =
        _charring_column(; lateral_shrinkage_law = χ -> 1 - 0.3χ, absorption = (1.0, 2.0))
    sol = Integration.solve(
        problem;
        use_ale = true,
        radiation_model = RADIATIVE_TRANSFER,
        integrator_policy = kencarp4_policy(),
        _TOL...,
    )
    @test sol.retcode === :Success
    def = sol.definition
    layout = def.layout
    topo = def.setup.topology
    ws = ResidualWorkspace(def, fill(300.0, n_cells(topo)))
    du = zeros(length(first(sol.raw_solution.u)))
    rate_scale = maximum(u -> abs(u[lateral_rate_index(layout)]), sol.raw_solution.u)
    # Every saved state but the last is the step's interpolant with its
    # algebraic rows from their constraints; the last is the integrator's own,
    # its rows as converged as the method's Newton iteration left them.
    radiation, area, rate, velocity = 0.0, 0.0, 0.0, 0.0
    for (t, u) in zip(sol.t[1:(end-1)], sol.raw_solution.u[1:(end-1)])
        residual!(du, u, def, t, ws)
        ds, c = buffers(ws, def, Float64)
        nodes = 1:n_nodes(topo)
        radiation = max(
            radiation,
            maximum(
                abs(du[radiation_index(layout, f, k)]) for f in nodes for
                k = 1:radiation_rows(layout)
            ),
        )
        area = max(area, abs(du[area_index(layout)]) / u[area_index(layout)])
        rate = max(rate, abs(du[lateral_rate_index(layout)]) / rate_scale)
        sweep = sum(abs, c.θ .* ds.V_eval) + sum(abs, ds.geometry.face_area .* ds.w)
        velocity =
            max(velocity, maximum(nd -> abs(du[velocity_index(layout, nd)]), nodes) / sweep)
    end
    @info "absorbing shrinking column: algebraic rows of the saved states" radiation area rate velocity
    # The incident flux is 5e4 W/m²; the rows hold to round-off.
    @test radiation <= 1e-10 * 5e4
    @test area <= 1e-12
    @test rate <= 1e-10
    @test velocity <= 1e-10
    u = sol.raw_solution.u[end]
    residual!(du, u, def, sol.t[end], ws)
    @test abs(du[area_index(layout)]) / u[area_index(layout)] <= 1e-10
end

# A state whose cross section is off its law: `consistent_state!`, the setup's
# and the deactivation event's path, sets the area before the radiation rows
# whose optical depths read it, so every algebraic row holds.
@testset "a consistent state holds its algebraic rows on a shrinking, absorbing column" begin
    problem =
        _charring_column(; lateral_shrinkage_law = χ -> 1 - 0.3χ, absorption = (1.0, 2.0))
    cp = setup(problem; use_ale = true, radiation_model = RADIATIVE_TRANSFER, _TOL...)
    def = cp.def
    layout = def.layout
    nodes = 1:n_nodes(def.setup.topology)
    u = copy(cp.u0)
    u[area_index(layout)] *= 1.01
    consistent_state!(u, def, cp.ws, 0.0)
    du = zeros(length(u))
    residual!(du, u, def, 0.0, cp.ws)
    ds, c = buffers(cp.ws, def, Float64)
    sweep = sum(abs, c.θ .* ds.V_eval) + sum(abs, ds.geometry.face_area .* ds.w)
    @test u[area_index(layout)] ≈ cp.u0[area_index(layout)] rtol = 1e-14
    @test maximum(
        abs(du[radiation_index(layout, f, k)]) for f in nodes for
        k = 1:radiation_rows(layout)
    ) <= 1e-10 * 5e4
    @test abs(du[area_index(layout)]) <= 1e-12 * u[area_index(layout)]
    @test maximum(nd -> abs(du[velocity_index(layout, nd)]), nodes) <= 1e-10 * sweep
end

# Wood holding water in equilibrium with its pore vapour, sealed, heated and
# cooled through its top face: the water evaporates as the slab heats, the
# vapour moves inside it and condenses again as it cools.
function _sealed_wet(n)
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
        name = :sealed_wet,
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
    T0 = 300.0
    ξc = (400.0, 40.0, 0.0, 0.0)
    ξ_v = equilibrium_vapour_concentration(material, ξc, T0)
    p_v = equilibrium_vapour_pressure(material, ξc, T0)
    ξ_air = background_gas_concentration(material, :air, ξc, T0; P = 101325.0 - p_v)
    ambient(t) = t < 100.0 ? 300.0 + 100.0 * sinpi(t / 100.0)^2 : 300.0
    return PyrolysisProblem(
        mesh = uniform_mesh(0.002, n),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = ConvectiveBC(h = 50.0, T_inf = ambient),
                bottom = AdiabaticBC(),
            ),
            mass = (top = ImpermeableBC(), bottom = ImpermeableBC()),
        ),
        T_initial = z -> T0,
        ξ_initial = [z -> ξc[1], z -> ξc[2], z -> ξ_v, z -> ξ_air],
        tspan = (0.0, 200.0),
        output_times = collect(0.0:2.0:200.0),
    )
end

# The pore vapour is a trace on its cell's mass scale, and the exchange
# multiplies the error of its interpolant by the exchange rate: in the
# temperature form, where the recorder reads the interpolant, the vapour's
# production, and the latent heat with it, is integrated to the tolerance only
# once the vapour is resolved. At a relative tolerance of 1e-6 the energy
# ledger of this slab closes to 6e-3 there; the defect falls with the
# tolerance. In the inventory form the recorder takes the method's own
# quadrature over the steps' stages and the ledgers close to round-off.
@testset "the recorder on a sealed wet slab: $(energy) form" for energy in
                                                                 (:temperature, :enthalpy)
    runs = map((1e-8, 1e-10)) do reltol
        rec = ConservationRecorder()
        sol = Integration.solve(
            _sealed_wet(8);
            energy_state = energy,
            callback = rec,
            reltol,
            abstol = reltol / 100,
        )
        @test sol.retcode === :Success
        @test rec.steps == sol.statistics.accepted
        (;
            sol,
            audit = conservation_audit(sol, rec),
            vapour = gas_species_audit(sol, rec).species.vapour,
        )
    end
    coarse, fine = runs
    @info "sealed wet slab ($energy), reltol 1e-8 and 1e-10" coarse.audit.energy fine.audit.energy coarse.vapour fine.vapour
    x = fine.sol.extras
    # The water moved both ways.
    @test maximum(x.evaporation_rate) > 0 && maximum(x.condensation_rate) > 0
    for run in runs
        # Nothing crosses the faces: the mass is the start's to round-off.
        @test run.audit.mass.inflow == 0
        @test abs(run.audit.mass.defect) <= 1e-12 * run.audit.mass.initial
        @test run.vapour.escape == 0 && run.vapour.ingress == 0
    end
    # The heat through the face is what the slab's energy gained, the phase
    # change's heat included, and the vapour's change is its production: in
    # the inventory form to round-off at either tolerance, in the temperature
    # form to the integrator's error, which falls with the tolerance.
    @test abs(fine.audit.energy.inflow) > 0
    @test abs(fine.vapour.production) > 0
    if energy === :enthalpy
        for run in runs
            @test abs(run.audit.energy.relative) <= 1e-11
            @test abs(run.vapour.defect) <= 1e-12 * run.audit.mass.initial
        end
    else
        @test abs(fine.audit.energy.defect) < abs(coarse.audit.energy.defect) / 10
        @test abs(fine.vapour.defect) < abs(coarse.vapour.defect) / 10
    end
    @test abs(fine.audit.energy.relative) <= 3e-6
    @test abs(fine.vapour.relative) <= 1e-3
end

# The recorder on planar meshes: the full tier only (the pull-request workflow
# sets `PYROLYSIS_TEST_FAST=1`).
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# A 2 cm × 1 cm slab of 4 × 8 cells of reacting wood, or of an inert solid,
# heated on top, its bottom adiabatic and its sides adiabatic unless `sides`
# gives their condition, for two seconds.
function _slab(;
    top = RadiativeFluxBC(5e4) +
          RadiativeBC(T_inf = 300.0) +
          ConvectiveBC(h = 10.0, T_inf = 300.0),
    sides = AdiabaticBC(),
    inert = false,
    tspan = (0.0, 2.0),
)
    material =
        inert ?
        Material(
            name = :inert,
            components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        ) :
        Material(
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
        )
    return PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 0.02; length = 5),
            collect(range(0.0, 0.01; length = 9)),
        ),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = top, bottom = AdiabaticBC(), left = sides, right = sides),
        ),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = inert ? [x -> 800.0] : [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = tspan,
    )
end

# A mesh velocity turning the slab about its centre, its sense alternating.
_swirl(x, t) = 1e-4 * SVector(-(x[2] - 0.005), x[1] - 0.01) * sin(2π * t)

# Heat through three tags under a flux that varies along the top; a moving
# metric with the reaction's strain rates; a prescribed mesh velocity over a
# solid at rest, whose faces carry mass and its enthalpy both ways.
const _PLANAR_DECKS = (
    "open sides" => (
        () -> _slab(
            top = RadiativeFluxBC(
                AtFace((x, t) -> 5e4 * (1 - 0.3abs(x[1] - 0.01) / 0.01)),
            ) + RadiativeBC(T_inf = 300.0),
            sides = ConvectiveBC(h = 15.0, T_inf = 300.0),
        ),
        (;),
    ),
    "potential closure" => (
        () -> _slab(),
        (; use_ale = true, closure = :potential, slip = (:left => 1, :right => 1)),
    ),
    "prescribed velocity" => (
        () -> _slab(inert = true, top = HeatFluxBC(2e4)),
        (; use_ale = true, correction = PrescribedCorrection(_swirl)),
    ),
)

# The solve of `problem` under the recorder and its audit. With `mass_leaves`
# the mesh sweeps the solid out through a face: a tenth of the mass and more
# leaves, and the mass ledger closes on it to 1e-6.
function _recorder_audit(problem, options, energy, reltol; mass_leaves = false)
    rec = ConservationRecorder()
    sol = Integration.solve(
        problem;
        energy_state = energy,
        reltol,
        abstol = reltol / 100,
        callback = rec,
        options...,
    )
    @test sol.retcode === :Success
    @test rec.steps == sol.statistics.accepted
    audit = conservation_audit(sol, rec)
    @test audit.mass.final ≈ sol.extras.live_mass[end] rtol = 1e-12
    if mass_leaves
        @test abs(audit.mass.inflow) > 0.1 * audit.mass.initial
        @test abs(audit.mass.relative) <= 1e-6
    else
        # No net mass crosses the boundary: no face carries any without a
        # prescribed velocity, a rotation carries none net and a swirl none to
        # first order in its displacement. The mass is the start's to
        # round-off.
        @test abs(audit.mass.defect) <= 1e-12 * audit.mass.initial
    end
    return audit
end

if !_fast()
    @testset "the recorder on a planar mesh: $(deck), $(energy) form" for (
            deck,
            (build, options),
        ) in _PLANAR_DECKS,
        energy in (:temperature, :enthalpy)

        coarse = _recorder_audit(build(), options, energy, 1e-6)
        deck == "prescribed velocity" || @test coarse.mass.inflow == 0
        if energy === :enthalpy
            @test abs(coarse.energy.relative) <= 1e-6
        else
            # The temperature form's defect is the integrator's: it falls with
            # the tolerance.
            fine = _recorder_audit(build(), options, energy, 1e-8)
            @info "planar recorder ($deck, temperature form), reltol 1e-6 and 1e-8" coarse.energy fine.energy
            @test abs(fine.energy.defect) < abs(coarse.energy.defect) / 10
        end
    end
end

# A column compressed under a prescribed mesh velocity: an inert solid on
# nodes at 0.01 (b/8)^1.6 m, b = 0:8, heated at the top by 2e4 W/m², its mesh
# moving at w = −s z over the solid at rest. Every height shrinks by e^{−st},
# and the top face sweeps the solid out through it, carrying its mass and
# enthalpy: half the mass has left when the thickness, a line's own or that of
# a box's columns, has halved, at ln 2 / s.
const _S = 0.2
const _T_STOP = log(2) / _S
const _HEIGHTS = 0.01 .* (collect(0:8) ./ 8) .^ 1.6
const _Q = 2e4

function _compressed(mesh, thermal)
    return PyrolysisProblem(
        mesh = mesh,
        material = Material(
            name = :inert,
            components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        ),
        bc_set = BoundaryConditionSet(thermal = thermal),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 6.0),
        output_times = collect(0.0:0.5:6.0),
    )
end

# `problem` on a mesh of the same nodes, cells and boundary tags that declares
# no columns.
function _without_columns(problem)
    (; faces, cells) = problem.mesh.topology
    return PyrolysisProblem(
        mesh = cell_mesh(
            problem.mesh.positions,
            [cell.nodes for cell in cells];
            tag = (i, k, s) -> faces[cells[i].faces[2k-1+s]].tag,
            pinned = (:bottom,),
        ),
        material = problem.material,
        bc_set = problem.bc_set,
        T_initial = problem.T_initial,
        ξ_initial = problem.ξ_initial,
        tspan = problem.tspan,
    )
end

# The thickness the stop of `deck` measures, at the end of `sol`: the line's
# own, the shortest of the box's columns or the reacting slab's thinnest cell.
function _stopped_thickness(deck, sol)
    deck == "line" && return sol.extras.thickness_history[end]
    deck == "box" && return minimum(sol.columns.thickness[:, end])
    return sol.extras.min_cell_thickness[end]
end

# Each deck: the problem, the solve's options, its exposed area per metre of
# depth (`NaN` where the stop's time is not known in closed form) and the
# warning that names what the stop measured: a line of nodes along the box's
# columns, a cell of the reacting slab, whose mesh declares no columns, and
# `nothing` on a line, whose stop measures the whole thickness. The reacting
# slab's top cell of column 3, under the peak of the flux, thins fastest
# (cell 31).
const _STOP_DECKS = (
    "line" => (
        () -> _compressed(
            line_mesh(_HEIGHTS),
            (top = HeatFluxBC(_Q), bottom = AdiabaticBC()),
        ),
        (;
            use_ale = true,
            correction = PrescribedCorrection((z, t) -> -_S * z),
            min_thickness = 0.005,
        ),
        1.0,
        nothing,
    ),
    "box" => (
        () -> _compressed(
            box_mesh(range(0.0, 0.02; length = 5), _HEIGHTS),
            (
                top = HeatFluxBC(_Q),
                bottom = AdiabaticBC(),
                left = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
        ),
        (;
            use_ale = true,
            correction = PrescribedCorrection((x, t) -> SVector(0.0, -_S * x[2])),
            min_thickness = _HEIGHTS[end] / 2,
        ),
        0.02,
        # The five columns' lengths agree to an ulp: any of them.
        r"the line of nodes from node [1-5] \(:bottom\) to node 4[1-5] \(:top\) is",
    ),
    "reacting slab" => (
        () -> _without_columns(
            _slab(
                top = RadiativeFluxBC(
                    AtFace((x, t) -> 5e4 * (1 - 0.6abs(x[1] - 0.0125) / 0.0125)),
                ) + RadiativeBC(T_inf = 300.0),
                tspan = (0.0, 60.0),
            ),
        ),
        (;
            use_ale = true,
            closure = :potential,
            slip = (:left => 1, :right => 1),
            min_thickness = 0.97 * 0.01 / 8,
        ),
        NaN,
        r"cell 31 is",
    ),
)

# The stop falls inside a step: `integrate` sets no stopping times, so the
# step that reaches it is one the controller proposed past it, the event cuts
# it at the root and the recorder books the step up to the cut.
if !_fast()
    @testset "the recorder across the thickness stop: $(deck), $(name) policy, $(energy) form" for (
            deck,
            (build, options, A, named),
        ) in _STOP_DECKS,
        (name, policy) in (("default", default_policy()), ("KenCarp4", kencarp4_policy())),
        energy in (:temperature, :enthalpy)

        rec = ConservationRecorder()
        solved() = Integration.solve(
            build();
            energy_state = energy,
            reltol = 1e-6,
            abstol = 1e-8,
            callback = rec,
            integrator_policy = policy,
            options...,
        )
        sol =
            named === nothing ? solved() :
            (@test_logs (:warn, named) match_mode = :any solved())
        @test sol.retcode === :Terminated &&
              sol.outcome === :min_thickness &&
              succeeded(sol)
        if isfinite(A)
            # Ten times the largest offset measured over both policies and
            # forms, 1.09e-7 s (the box under KenCarp4, inventory form).
            @test abs(sol.t[end] - _T_STOP) <= 1.1e-6
        end
        @test _stopped_thickness(deck, sol) ≈ options.min_thickness rtol = 1e-3
        # The last step was booked up to the cut, not whole and not `NaN`.
        @test !isnan(rec.cut) && isapprox(sol.t[end], rec.cut; rtol = 1e-10)
        @test rec.steps == sol.statistics.accepted
        @test snapshot_times(sol)[end] == sol.t[end]
        audit = conservation_audit(sol, rec)
        @test isfinite(audit.mass.defect) && isfinite(audit.energy.defect)
        if isfinite(A)
            # Half the mass leaves; the heat applied less the enthalpy the
            # leaving mass carries is not small.
            @test abs(audit.mass.inflow) > 0.1 * audit.mass.initial
            @test abs(audit.energy.inflow) > 0.05 * _Q * A * _T_STOP
            @test abs(audit.energy.inflow) > 1e3 * abs(audit.energy.defect)
        else
            @test audit.mass.inflow == 0
            @test abs(audit.mass.defect) <= 1e-12 * audit.mass.initial
        end
        if energy === :enthalpy
            isfinite(A) && @test abs(audit.mass.relative) <= 1e-6
            @test abs(audit.energy.relative) <= 1e-6
        else
            @info "recorder across the stop ($deck, $name policy, temperature form)" audit.mass audit.energy
        end
    end
end

# A 2 × 2 box of an inert solid at rest, heated on top, whose centre node a
# prescribed mesh velocity moves toward the far corner, until the cell there is
# about to fold.
function _folding_box()
    return PyrolysisProblem(
        mesh = box_mesh([0.0, 0.5, 1.0], [0.0, 0.5, 1.0]),
        material = Material(
            name = :inert,
            components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2),),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
end
_to_far_corner(x, t) = 16x[1] * (1 - x[1]) * x[2] * (1 - x[2]) * SVector(1.0, 1.0)

if !_fast()
    @testset "the recorder across the validity stop: $(name) policy, $(energy) form" for (
            name,
            policy,
        ) in (
            ("default", default_policy()),
            ("KenCarp4", kencarp4_policy()),
        ),
        energy in (:temperature, :enthalpy)

        rec = ConservationRecorder()
        sol =
            @test_logs (:warn, r"cell 4 is about to fold") match_mode = :any Integration.solve(
                _folding_box();
                energy_state = energy,
                reltol = 1e-6,
                abstol = 1e-8,
                callback = rec,
                integrator_policy = policy,
                use_ale = true,
                correction = PrescribedCorrection(_to_far_corner),
            )
        @test sol.retcode === :Terminated && sol.outcome === :invalid_cell
        # The last step was booked up to the cut.
        @test !isnan(rec.cut) && isapprox(sol.t[end], rec.cut; rtol = 1e-10)
        @test rec.steps == sol.statistics.accepted
        audit = conservation_audit(sol, rec)
        # The mesh moves inside a fixed outline: nothing enters or leaves.
        @test audit.mass.inflow == 0
        @test abs(audit.mass.defect) <= 1e-12 * audit.mass.initial
        # The heat that entered through the top is booked up to the cut as well.
        @test audit.energy.inflow > 0
        energy === :enthalpy && @test abs(audit.energy.relative) <= 1e-6
        past_cut = sol.t[end] - rec.cut
        mass_defect = audit.mass.defect / audit.mass.initial
        @info "recorder across the validity stop ($name policy, $energy form)" sol.t[end] past_cut rec.steps mass_defect audit.energy
    end
end

# The recorder on meridian sections: a section of 4 × 8 cells, 1 cm × 1 cm
# from the axis, revolved over the full turn, its face areas and cell volumes
# growing with the radius and its axis faces of no area; the full tier only.
const _R_SECTION = 0.01

# The material of `_slab` on the section, under the conditions `thermal` and
# the bottom adiabatic; the axis takes none.
function _section(; thermal, inert = false, tspan = (0.0, 2.0))
    return PyrolysisProblem(
        mesh = box_mesh(
            collect(range(0.0, _R_SECTION; length = 5)),
            collect(range(0.0, 0.01; length = 9));
            coordinates = Cylindrical(),
        ),
        material = _slab(; inert).material,
        bc_set = BoundaryConditionSet(thermal = (; bottom = AdiabaticBC(), thermal...)),
        T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
        ξ_initial = inert ? [x -> 800.0] : [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = tspan,
    )
end

# Reacting wood on a fixed mesh: heat through the top under a flux falling
# with the radius and through the convective side, two tags whose face areas
# grow with the radius.
_section_fixed() = _section(
    thermal = (
        top = RadiativeFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.3x[1] / _R_SECTION))) +
              RadiativeBC(T_inf = 300.0),
        right = ConvectiveBC(h = 15.0, T_inf = 300.0),
    ),
)

# An inert section heated on top, its side convective, until `t_end`.
_section_inert(t_end) = _section(
    inert = true,
    thermal = (top = HeatFluxBC(_Q), right = ConvectiveBC(h = 15.0, T_inf = 300.0)),
    tspan = (0.0, t_end),
)

# A mesh velocity circulating about the section's centre, its sense
# alternating; its radial component carries the radius, so it vanishes on the
# axis. On the side its radial component is odd about the mid-height, and it
# moves the two ends alike: the mass it sweeps across the boundary cancels to
# first order in the displacement, and what remains, about 1e-12 of the mass,
# is second order. Its deck asserts the mass defect, not a zero inflow, and
# ends at 1.3 s, not a whole number of periods.
_swirl_section(x, t) =
    1e-4 * SVector(-(x[2] - 0.005) * x[1] / _R_SECTION, x[1] - 0.005) * sin(2π * t)

# Per deck: the problem, the solve's options, what crosses the boundary (no
# mass, `:sealed`; mass both ways and none net, `:balanced`; or mass leaving,
# `:leaving`: the mesh compressed along the axis at w = −s z, the top face
# sweeping the solid out through it, a third of the mass by 2 s), and the
# tolerance the temperature form's defect at `reltol` 1e-6 is compared with.
# The swirl's is 1e-9: its defect at 1e-6 is about 1e-10 of the gross, four
# orders below the tolerance, and changes sign, so over two decades its fall
# depends on where the run ends; over three it falls by more than 30 at every
# end time.
const _SECTION_DECKS = (
    "fixed, reacting" => (_section_fixed, (;), :sealed, 1e-8),
    "a prescribed swirl" => (
        () -> _section_inert(1.3),
        (; use_ale = true, correction = PrescribedCorrection(_swirl_section)),
        :balanced,
        1e-9,
    ),
    "compressed along the axis" => (
        () -> _section_inert(2.0),
        (;
            use_ale = true,
            correction = PrescribedCorrection((x, t) -> SVector(0.0, -_S * x[2])),
        ),
        :leaving,
        1e-8,
    ),
)

# The ledgers of one deck in one form: the inventory form's energy closes to
# 1e-6 at `reltol` 1e-6; the temperature form's defect is the integrator's and
# falls tenfold from `reltol` 1e-6 to `fine_reltol`.
function _section_ledger(deck, build, options, crossing, fine_reltol, energy)
    leaves = crossing === :leaving
    coarse = _recorder_audit(build(), options, energy, 1e-6; mass_leaves = leaves)
    crossing === :sealed && @test coarse.mass.inflow == 0
    if energy === :enthalpy
        @test abs(coarse.energy.relative) <= 1e-6
    else
        fine = _recorder_audit(build(), options, energy, fine_reltol; mass_leaves = leaves)
        @info "recorder on a meridian section ($deck, temperature form), reltol 1e-6 and $fine_reltol" coarse.energy fine.energy coarse.mass fine.mass
        @test abs(fine.energy.defect) < abs(coarse.energy.defect) / 10
    end
    return nothing
end

if !_fast()
    @testset "the recorder on a meridian section: $(deck), $(energy) form" for (
            deck,
            (build, options, crossing, fine_reltol),
        ) in _SECTION_DECKS,
        energy in (:temperature, :enthalpy)

        _section_ledger(deck, build, options, crossing, fine_reltol, energy)
    end
end

# The recorder on an open-sided box: a 4 cm × 1 cm box of 8 × 6 cells of a
# wood that chars and makes a gas, its pores holding air at the reservoir's
# pressure, heated on top; the top and both sides exchange heat and gas with
# air through the analogy film, the bottom is closed. The gas moves under the
# lumped law with its transfer coefficient alone, the lumped law with Darcy
# flow or the dusty-gas law; 30 s. Gas leaves and air enters through three
# tags whose surface compositions are solved per face.
function _open_box(model)
    λ, κ, transport = if model === :lumped
        1e-5, 0.0, LumpedTransfer()
    elseif model === :darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0, 1e-13, DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
        λ,
        κ,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        λ = 3λ,
        κ = 10κ,
    )
    material = Material(
        name = :wood,
        components = (
            wood,
            char,
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
            GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026),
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
        gas_transport = transport,
    )
    air() =
        AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,)))
    side = ConvectiveBC(h = 10.0, T_inf = 300.0)
    ρ_air = 101325.0 * 0.029 / (R_GAS * 300.0)
    return PyrolysisProblem(
        mesh = box_mesh(
            collect(range(0.0, 0.04; length = 9)),
            collect(range(0.0, 0.01; length = 7)),
        ),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(5e4) +
                      RadiativeBC(T_inf = 300.0) +
                      ConvectiveBC(h = 10.0, T_inf = 300.0),
                bottom = AdiabaticBC(),
                left = side,
                right = side,
            ),
            mass = (top = air(), bottom = ImpermeableBC(), left = air(), right = air()),
        ),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0, x -> ρ_air * (1 - 500.0 / 1500.0)],
        tspan = (0.0, 30.0),
        output_times = collect(0.0:3.0:30.0),
    )
end

# The inventory form closes every ledger to round-off: the mass, the energy
# and each gas, each relative to its throughput (measured: mass at most
# 4.9e-13, energy 2.0e-15, a gas 1.9e-14). The temperature form's defects are
# the integrator's and are not asserted: mass 7.3e-7, 1.7e-6 and 9.4e-6,
# energy 2.6e-8, 4.0e-8 and 2.1e-7, a gas up to 1.5e-6, 1.6e-5 and 8.8e-5 (the
# dusty-gas law's air) under the three models in turn. The surface solve of
# each open tag takes at most four iterations at every saved time; its
# residual there is at most 3.6e-16, 6.1e-15 and 2.1e-14 on the top and
# 5.4e-13, 1.6e-12 and 1.9e-12 on the sides.
function _open_box_ledgers(model)
    rec = ConservationRecorder()
    sol = Integration.solve(
        _open_box(model);
        energy_state = :enthalpy,
        callback = rec,
        _TOL...,
    )
    @test sol.retcode === :Success
    @test rec.steps == sol.statistics.accepted
    audit = conservation_audit(sol, rec)
    # Gas leaves the box.
    @test audit.mass.inflow < 0
    @test abs(audit.mass.relative) <= 1e-6
    @test abs(audit.energy.relative) <= 1e-6
    species = gas_species_audit(sol, rec).species
    @test species.gas.escape > 0
    for s in values(species)
        @test abs(s.relative) <= 1e-6
    end
    for tag in (:top, :left, :right)
        @test maximum(sol.gas.boundary[tag].iterations) <= 4
    end
    return nothing
end

if !_fast()
    @testset "the recorder on an open-sided box: $(model)" for model in
                                                               (:lumped, :darcy, :dusty)
        _open_box_ledgers(model)
    end
end
