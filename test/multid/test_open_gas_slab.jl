using Test
using Logging
using Pyrolysis
using Pyrolysis.Physics: TransportFailure
using Pyrolysis.Integration: setup, integrate, kencarp4_policy, fbdf_policy
using OrdinaryDiffEq: DiscreteCallback

# A slab of charring wood whose gas leaves through three kinds of open boundary, on a
# fixed mesh: under each transport model it reaches its end without losing the root of a
# face's surface solve, and a surface solve that does fail, at any evaluation of a solve,
# ends the solve by a return code and never by an exception.

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# ============================================================================
# The slab
# ============================================================================

# A wood that chars and makes a pyrolysis gas (wood, char, the gas, air in its pores)
# under one of the three transport models: the lumped law with the gas transfer
# coefficient alone, the lumped law with Darcy flow, the dusty-gas law.
function _wood(model)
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
        k = (0.10, 1e-4),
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
        λ = 3λ,
        κ = 10κ,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    pyrolysis = Reaction(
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
        reactions = (pyrolysis,),
        gas_transport = transport,
    )
end

const _RESISTANCE = 5e7

# The slab, 4 cm × 1 cm of `nx` × `nz` cells, to `t_end`: its top heated and open through
# the film, :left open behind the hydraulic resistance `resistance`, :right in direct
# contact with a reservoir at a higher pressure, the bottom closed; its start graded in
# depth.
function _slab(model, nx, nz; t_end, output_times, resistance = _RESISTANCE)
    air = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))
    mixture = GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7))
    side = ConvectiveBC(h = 10.0, T_inf = 300.0)
    thermal = (
        top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0) + side,
        bottom = AdiabaticBC(),
        left = side,
        right = side,
    )
    mass = (
        top = AmbientGasBC(air),
        bottom = ImpermeableBC(),
        left = ConvectivePressureBC(air; resistance, flow = :mass),
        right = AmbientGasBC(mixture; film = nothing),
    )
    return PyrolysisProblem(;
        mesh = box_mesh(
            range(0.0, 0.04; length = nx + 1),
            range(0.0, 0.01; length = nz + 1),
        ),
        material = _wood(model),
        bc_set = BoundaryConditionSet(; thermal, mass),
        T_initial = x -> 600.0 + 2e4 * x[end],
        ξ_initial = [
            x -> 450.0 - 1e4 * x[end],
            x -> 15.0 + 1e3 * x[end],
            x -> 0.5 + 20 * x[end],
            x -> 0.4,
        ],
        tspan = (0.0, t_end),
        output_times,
    )
end

# ============================================================================
# The slab reaches its end
# ============================================================================

function _reaches_its_end(model, form)
    problem = _slab(model, 20, 10; t_end = 1.0, output_times = [0.0, 1.0])
    solution = @test_logs min_level = Logging.Warn solve(
        problem;
        use_ale = false,
        energy_state = form,
    )
    @test solution.retcode === :Success
    @test last(solution.t) == 1.0
    @test solution.statistics.transport_rejections == 0
end

@testset "the open gas slab reaches its end under each transport model: lumped, $(form) form" for form in
                                                                                                  (
    :temperature,
    :enthalpy,
)
    _reaches_its_end(:lumped, form)
end

if !_fast()
    @testset "the open gas slab reaches its end under each transport model: $(model), $(form) form" for model in
                                                                                                        (
            :darcy,
            :dusty,
        ),
        form in (:temperature, :enthalpy)

        _reaches_its_end(model, form)
    end
end

# ============================================================================
# A failure of a surface solve ends the solve by a return code
# ============================================================================

# The resistance of the slab as a law of temperature that counts its evaluations and
# raises a transport failure at those in `failing`. The surface solves behind it read it
# in every residual, with plain numbers, and in every Jacobian, with dual ones.
struct _FailingResistance <: Function
    evaluations::Base.RefValue{Int}
    failing::Base.RefValue{UnitRange{Int}}
end
_FailingResistance() = _FailingResistance(Ref(0), Ref(1:0))
function (law::_FailingResistance)(T)
    n = law.evaluations[] += 1
    n in law.failing[] &&
        throw(TransportFailure(:planted, "the resistance's evaluation $n"))
    return oftype(T, _RESISTANCE)
end

# One solve of the slab at 6 × 4 cells to 0.02 s as `case` states it, its resistance
# failing at the evaluations `failing` after the set-up: the solution, the conservation
# recorder where the case has one, the warnings, the resistance's evaluations, and the
# time and state of the start and of every accepted step.
function _solve_failing(case, failing)
    law = _FailingResistance()
    problem = _slab(
        case.model,
        6,
        4;
        t_end = 0.02,
        output_times = [0.0, 0.01, 0.02],
        resistance = law,
    )
    prepared = setup(problem; use_ale = false, energy_state = case.form)
    law.evaluations[] = 0
    law.failing[] = failing
    recorder = case.recorded ? ConservationRecorder() : nothing
    steps = [(problem.tspan[1], copy(prepared.u0))]
    stepped = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> push!(steps, (integrator.t, copy(integrator.u)));
        save_positions = (false, false),
    )
    callback = case.recorded ? (recorder, stepped) : stepped
    logger = Test.TestLogger(min_level = Logging.Warn)
    solution = with_logger(logger) do
        integrate(prepared; callback, case.options...)
    end
    warnings = [string(log.message) for log in logger.logs]
    return (; solution, recorder, warnings, evaluations = law.evaluations[], steps)
end

# What the integrator made of a solve: its step counts and the state it ended on.
_trajectory(solution) = (
    solution.raw_solution.t,
    solution.raw_solution.u,
    solution.statistics.accepted,
    solution.statistics.rejected,
)

# The case's solve with its resistance failing at evaluation `place`, once or from there
# on, beside `plain`, the solve whose resistance holds. Whatever that evaluation is for,
# the solve returns. A failure the integrator meets, in a residual or a Jacobian of a step
# or in the test of its proposal, is counted; it ends the solve where it stays, and always
# at a fixed step: at the state before a step whose linear solve it fails, at the accepted
# state whose own residual it fails. A failure that a reader of the solution alone meets,
# an output or the recorder, is reported with a warning and leaves the trajectory as it is.
function _ends_by_a_return_code(case, place, onward, plain)
    run = _solve_failing(case, place:(onward ? typemax(Int) : place))
    solution = run.solution
    adaptive = get(case.options, :adaptive, true)
    reported(text) = count(contains(text), run.warnings)
    # A fixed step accepted at a state whose residual fails, against one refused by its
    # linear solve.
    inadmissible = reported("solve(): the fixed step accepted at t = ")
    stopped = adaptive ? :DtLessThanMin : inadmissible == 1 ? :Failure : :ConvergenceFailure
    unknown_ledger = reported("integrate(): the conservation ledger is unknown from t = ")
    unknown_outputs = reported("integrate(): the outputs at t = ")
    @test solution.retcode in (:Success, stopped)
    met = solution.statistics.transport_rejections > 0
    if met
        # Met once under Rodas5P, a failure rejects its step, and the solve goes on, a
        # Jacobian that failed evaluated again. KenCarp4 and FBDF keep the Jacobian of the
        # state a step starts from, and end where it failed.
        ending = onward || !adaptive ? stopped : :Success
        newton = haskey(case.options, :integrator_policy)
        (onward || !newton) && @test solution.retcode === ending
        # A step the failure refuses through its linear solve is one of `rejected` under
        # Rodas5P, beside those the integrator counts itself, and under a Newton method
        # one of `nonlinear_failures` alone.
        (; accepted, rejected, nonlinear_failures) = solution.statistics
        refused = rejected - solution.raw_solution.stats.nreject
        @test newton ? refused == 0 : nonlinear_failures == 0
        onward && adaptive && @test (newton ? nonlinear_failures : refused) > 1
        if !adaptive
            @test rejected == 1 - inadmissible
            @test (solution.raw_solution.t[end], solution.raw_solution.u[end]) ==
                  plain.steps[accepted+1]
        end
    else
        @test solution.retcode === :Success
        @test isequal(_trajectory(solution), _trajectory(plain.solution))
        # One reader reports one failure; none is raised past the last evaluation.
        raised = run.evaluations >= place
        onward || @test unknown_ledger + unknown_outputs == Int(raised)
    end
    if onward
        # Half of the evaluations are still to come: some are the integrator's.
        2place <= plain.evaluations && @test met
        met && @test reported(
            r"^solve\(\): stopped at t = .* raised gas transport planted: ",
        ) == 1
    elseif solution.retcode === stopped
        @test reported(r"^solve\(\): stopped at t = .* raised gas transport ") == 1
    end
    if case.recorded
        @test unknown_ledger <= 1
        @test isnan(run.recorder.energy_inflow) == (unknown_ledger == 1)
        @test isnan(run.recorder.mass_outflow) == (unknown_ledger == 1)
    end
end

function _ends_at_every_place(case)
    plain = _solve_failing(case, 1:0)
    @test plain.solution.retcode === :Success
    @test plain.solution.statistics.transport_rejections == 0
    @test isempty(plain.warnings)
    case.recorded && @test isfinite(plain.recorder.energy_inflow)
    for place in case.places, onward in (false, true)
        @testset "failing at evaluation $(place)$(onward ? " and from there on" : "")" begin
            _ends_by_a_return_code(case, place, onward, plain)
        end
    end
end

# The solves whose resistance fails: the transport model, the energy form, the
# integration's options, whether a conservation recorder reads the solve, and the
# evaluations the resistance fails at. One residual evaluates it 84 times (under the
# dusty-gas law 81) and one Jacobian 168 times (162). Each comment says what the
# evaluation is for; what is asserted holds wherever it lands. The fast tier runs the
# default integrator in the enthalpy form under Darcy flow, the full tier the rest too.
const _DEFAULT_CASES = (
    (
        name = "Rodas5P, enthalpy form",
        model = :darcy,
        form = :enthalpy,
        recorded = false,
        options = (;),
        places = (
            42, # the output at the start
            126, # the residual at the start
            252, # the first Jacobian
            966, # the test of the first proposal
            10328, # a Jacobian
            14326, # a stage of a step
            15330, # the output at 0.01 s
            18816, # the last Jacobian
            19614, # the last output
        ),
    ),
    (
        name = "Rodas5P with a conservation recorder",
        model = :darcy,
        form = :enthalpy,
        recorded = true,
        options = (;),
        places = (
            42, # the output at the start
            126, # the residual at the start
            252, # the first Jacobian
            966, # the test of the first proposal
            1050, # the recorder's derivatives of the rates along the first step's stages
            1428, # the recorder's rates at a stage of the first step
            2058, # a stage of the second step
            28938, # the output at 0.01 s
            36624, # the recorder's rates at a stage of the last step
            37002, # the last output
        ),
    ),
    (
        name = "Rodas5P at a fixed step",
        model = :darcy,
        form = :enthalpy,
        recorded = false,
        options = (; adaptive = false, dt = 2e-4),
        places = (
            42, # the output at the start
            252, # the first Jacobian
            966, # the admissibility of the first step's end
            21442, # a stage of a step
            42126, # the admissibility of a step's end
            42210, # the output at 0.01 s
            70042, # a Jacobian
            84210, # the admissibility of the last step's end
            84294, # the last output
        ),
    ),
)
const _FURTHER_CASES = (
    (
        name = "Rodas5P, temperature form",
        model = :darcy,
        form = :temperature,
        recorded = false,
        options = (;),
        places = first(_DEFAULT_CASES).places, # each lands as in the enthalpy form
    ),
    (
        name = "KenCarp4",
        model = :darcy,
        form = :enthalpy,
        recorded = false,
        options = (; integrator_policy = kencarp4_policy()),
        places = (
            42, # the residual the integrator starts from
            126, # the output at the start
            252, # the first Jacobian
            420, # a stage of the first step
            1596, # the last Jacobian
            1890, # the test of the first proposal
            21966, # the output at 0.01 s
            30870, # the test of the last proposal
            30954, # the last output
        ),
    ),
    (
        name = "KenCarp4 with a conservation recorder",
        model = :darcy,
        form = :enthalpy,
        recorded = true,
        options = (; integrator_policy = kencarp4_policy()),
        places = (
            42, # the residual the integrator starts from
            126, # the output at the start
            252, # the first Jacobian
            1596, # the last Jacobian
            1890, # the test of the first proposal
            2184, # the recorder's rates at a stage of the first step
            2730, # a stage of the second step
            30030, # the output at 0.01 s
            41244, # the recorder's rates at a stage of the last step
            41538, # the last output
        ),
    ),
    (
        name = "FBDF",
        model = :darcy,
        form = :enthalpy,
        recorded = false,
        options = (; integrator_policy = fbdf_policy()),
        places = (
            42, # the residual the integrator starts from
            126, # the output at the start
            252, # the solve's one Jacobian
            924, # the nonlinear solve of the first step
            1554, # the test of the first proposal
            7602, # the nonlinear solve of a step
            11466, # the test of a proposal
            19110, # the output at 0.01 s
            23562, # the last output
        ),
    ),
    (
        name = "Rodas5P, dusty gas",
        model = :dusty,
        form = :enthalpy,
        recorded = false,
        options = (;),
        places = (
            41, # the output at the start
            122, # the residual at the start
            243, # the first Jacobian
            932, # the test of the first proposal
            10044, # a Jacobian
            12282, # a stage of a step
            17343, # the output at 0.01 s
            20583, # the test of the last proposal
            20664, # the last output
        ),
    ),
)

@testset "a failure of a local solve ends the solve by a return code: $(case.name)" for case in
                                                                                        _DEFAULT_CASES

    _ends_at_every_place(case)
end

if !_fast()
    @testset "a failure of a local solve ends the solve by a return code: $(case.name)" for case in
                                                                                            _FURTHER_CASES

        _ends_at_every_place(case)
    end
end

# ============================================================================
# A failure at a state read inside a step
# ============================================================================

# A section of an inert solid on a moving mesh, solved by KenCarp4 with an output due at
# 0.05 s, inside a step, its top heated by a flux that raises a transport failure at the
# time `failing` alone. No stage of a step evaluates the flux at that time. The state read
# there takes its algebraic rows, the mesh's, from residuals at that time (a fixed mesh has
# none), so it meets the failure before the output does.
function _solve_read_inside(failing)
    flux = t -> t == failing ? throw(TransportFailure(:planted, "the flux at t = $t")) : 5e4
    solid = SolidComponent(:solid, ρ = 1000.0, c = 1000.0, k = 0.2)
    problem = PyrolysisProblem(
        mesh = box_mesh(range(0.0, 0.01; length = 4), range(0.0, 0.005; length = 5)),
        material = Material(name = :solid, components = (solid,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = HeatFluxBC(flux),
                bottom = AdiabaticBC(),
                left = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
        ),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 0.1),
        output_times = [0.0, 0.05, 0.1],
    )
    return solve(
        problem;
        use_ale = true,
        energy_state = :enthalpy,
        integrator_policy = kencarp4_policy(),
    )
end

function _failure_read_inside_a_step()
    plain = @test_logs min_level = Logging.Warn _solve_read_inside(NaN)
    @test plain.retcode === :Success
    solution = @test_logs(
        (:warn, r"the outputs at t = 0\.05 are unknown: .* gas transport planted: "),
        min_level = Logging.Warn,
        _solve_read_inside(0.05),
    )
    @test solution.retcode === :Success
    @test solution.statistics.transport_rejections == 0
    @test isequal(_trajectory(solution), _trajectory(plain))
    @test isnan(solution.surface_T[2])
    @test solution.surface_T[[1, 3]] == plain.surface_T[[1, 3]]
end

if !_fast()
    @testset "a failure of a local solve at a state read inside a step leaves that output unknown" begin
        _failure_read_inside_a_step()
    end
end
