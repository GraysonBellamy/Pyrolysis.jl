# ============================================================================
# Solve
# ============================================================================

"""
	solve(problem::PyrolysisProblem; energy_state = :temperature, abstol = 1e-8,
	      reltol = 1e-6, threshold = nothing, pressure_tolerance = 1.0,
	      maxiters = 1_000_000, dt = problem.dt_initial, adaptive = true,
	      dtmin = 1e-12, dtmax = Inf, saveat = problem.output_times,
	      callback = nothing, progress = false, use_ale = false,
	      min_thickness = 1e-6, radiation_model = SURFACE_ABSORPTION,
	      integrator_policy = default_policy(), sources = NoSources(),
	      deactivation = false, band = nothing, correction = nothing,
	      lagrangian = nothing, closure = nothing, slip = (), surface = nothing,
	      back = nothing, outflow = nothing, snapshots = nothing,
	      snapshot_file = nothing, probes = (;)) -> PyrolysisSolution

Solve `problem`: [`validate_problem`](@ref), [`setup`](@ref), [`integrate`](@ref).
`surface` and `back` name the boundary tags whose faces the solution's surface
and back series read, by default `:top` and `:bottom` where the mesh has them
([`series_tags`](@ref)); `outflow` names the boundary tags (a `Symbol` or a
collection of them) whose outflow is the numerator of `mass_loss_rate` and
`extras.MLR_gauge`, every boundary tag by default. None of the three changes
anything in the solve.

On a mesh of more than one dimension the solution's series are recorded at
the output times (`saveat`, read as the integrator reads it: a spacing, a
vector of times, or `Float64[]` for every accepted step; the state the solve
ends on always) by an observer of every accepted step, each from a residual
evaluation of its own, and the fields are kept as snapshots at the times of
`snapshots` (by default the output times, read by the same rules): in memory,
or with `snapshot_file` written to that file as they are taken
([`SnapshotStore`](@ref), [`snapshot`](@ref)). `probes = (name = point, …)`
names points of the reference mesh, each located once in the cell that holds
it (a point in no cell is refused), whose cell temperature and concentrations
`sol.probes[name]` records at every output time; the cell moves with the
solid, and under a prescribed mesh velocity, which moves the mesh over a
solid at rest, `probes` is refused. The integrator saves no state
but the one it ends on, and its steps are those of a solve without outputs.
A line keeps its fields at every saved time and refuses `snapshots`,
`snapshot_file` and `probes`.

The integrator is handed the mass-matrix system with the colored Jacobian, the
per-row absolute tolerances (`abstol` is the temperature tolerance [K]; the mass
and enthalpy rows take theirs from the cell's initial condensed mass and
`threshold`, whose default [`setup`](@ref) states), no initialization of its own,
and [`DomainCheck`](@ref) as its
domain test (admissibility, porosity and the constraint residuals of the
algebraic rows, on the proposals its error test accepts). `dt` is the first
step, and with `adaptive = false` the fixed step. `integrator_policy` holds the
method and its linear solver ([`rodas5p_policy`](@ref) and its siblings); a policy
that names no linear solver takes the default of the mesh and of its state's
unknowns ([`default_linear_solver`](@ref)). A per-step
observer records the largest constraint residual of the accepted states, ends
the solve with `ReturnCode.Failure` when the domain test gave up, caps the step
after a nonlinear failure of a Newton-based policy
([`FAILURE_MEMORY_GROWTH`](@ref); a Rosenbrock method has none) and applies the
policy's flag rule. A discrete `callback`, or each discrete callback of a
`CallbackSet`, is a read-only observer: the policy's flag rule follows its
`affect!`, so it leaves the trajectory unchanged under every policy; a
continuous callback's event raises the flag as any event does. `callback` may
also be a [`ConservationRecorder`](@ref), or a tuple of recorders and
callbacks. `progress` draws a progress bar, a read-only observer as well.

`use_ale`, `correction`, `lagrangian`, `deactivation`, `band`, `closure` and
`slip` are those of [`setup`](@ref). On a mesh of two or three
dimensions a moving mesh keeps its nodes to their columns (`closure = :column`, a
mesh of quadrilaterals that declares its columns where no closure is named),
is a slab between slip walls with one free surface (the potential closure with
`slip`), or moves with a prescribed velocity; the potential closure
without walls runs, and is not a model of a body shrinking freely on several
sides. There every accepted state holds a valid mesh: a proposed state with a
live cell whose map has a non-positive Jacobian determinant at a corner is
rejected and the step taken again, shorter. The solve ends with return code
`:Terminated` and outcome `:invalid_cell`, a warning naming the cell, where the
smallest corner determinant of a live cell falls to
[`CORNER_FRACTION_LIMIT`](@ref) of the mean over that cell's corners. A mesh that
starts with a live cell within that limit is refused, whichever moves it: the
column closure, the potential closure or a prescribed mesh velocity.
On a moving mesh the solve ends with return code
`:Terminated` and outcome `:min_thickness` when the thickness falls below
`min_thickness` [m] (default 1e-6): on a line the distance from the first node
to the outermost live one; on a mesh of more dimensions that declares its
columns the length along them of the shortest line of nodes
([`node_lines`](@ref Pyrolysis.Meshes.node_lines)), on one that declares none the
smallest extent of a live cell ([`cell_extents`](@ref Pyrolysis.Meshes.cell_extents)),
read at the steps' ends, with a warning naming the line or the cell, every one having
to start longer than `min_thickness`. Under gas transport it ends with `:Terminated`
where a live cell reaches the end of the declared transport domain
([`transport_domain`](@ref)), at the crossing an event locates on
[`transport_margin`](@ref), with a warning naming the cell: outcome
`:matrix_exhausted` when its matrix occupancy reaches `blend[2]` of a model
without an endpoint, `:unsupported_endpoint_occupancy` when it leaves what the
endpoint supports. On a fixed mesh of two or three dimensions whose gas flux
direction at a face depends on the state ([`Kernels.steady_direction`](@ref)),
it ends with `:Terminated` and outcome `:misaligned` at the first accepted
state where the K-orthogonality defect of the gas transport
([`Kernels.gas_orthogonality`](@ref)) exceeds 1°, which `setup` held it to at
the start, with a warning naming the face and the angle. On a moving mesh of
two dimensions with gas transport it ends with `:Terminated` and outcome
`:misaligned` at the first accepted state where the share of a face's gas
conductance along the grain that the two-point flux leaves out
([`Kernels.dropped_conductance`](@ref)) passes
[`DROPPED_CONDUCTANCE_LIMIT`](@ref), with a warning naming the face, the share
and the tilt of its row, or where the alternation of the mesh's rows from one
column to the next ([`row_alternation`](@ref Pyrolysis.Meshes.row_alternation))
passes [`ROW_ALTERNATION_LIMIT`](@ref), with a warning naming the face, the
alternation and the limit. With `deactivation`, cells are deactivated in events
([`deactivate!`](@ref)): an event is located inside the
step at the first time a live cell reaches its threshold (the first root of
[`threshold_margin`](@ref)) and applied at the interpolated state
there, the threshold and the band widened by `reltol` (`deactivate!`'s
`slack`): the cells that go are the runs the widened tests take, which hold the
crossing cell; at the end of every step the cells below the
threshold go in one event, the safety net for a crossing the location does not
see. The solve ends with `:Terminated` when the last cell goes or when a cell below the
threshold lies beneath live cells the pass cannot take it through, a cavity
(outcome `:interior`, with a warning naming the cell), and with `:Failure` when an event leaves
the state inadmissible (a merge's receiver held to its own mass tolerances,
as the domain test holds every later proposal) or no consistent node
velocities. The state a solve
ends on is always saved, whether or not `saveat` names its time.
"""
function solve(
    problem::PyrolysisProblem;
    energy_state::Symbol = :temperature,
    abstol::Real = 1e-8,
    reltol::Real = 1e-6,
    threshold::Union{Nothing,Real} = nothing,
    pressure_tolerance::Real = 1.0,
    maxiters::Int = 1_000_000,
    dt::Real = problem.dt_initial,
    adaptive::Bool = true,
    dtmin::Real = 1e-12,
    dtmax::Real = Inf,
    saveat = problem.output_times,
    callback = nothing,
    progress::Bool = false,
    use_ale::Bool = false,
    min_thickness::Real = 1e-6,
    radiation_model::RadiationModel = SURFACE_ABSORPTION,
    integrator_policy::IntegratorPolicy = default_policy(),
    sources = NoSources(),
    deactivation::Bool = false,
    band::Union{Nothing,Real} = nothing,
    correction::Union{Nothing,Correction} = nothing,
    lagrangian::Union{Nothing,AbstractVector{<:Integer}} = nothing,
    closure::Union{Nothing,Symbol} = nothing,
    slip = (),
    surface::Union{Nothing,Symbol} = nothing,
    back::Union{Nothing,Symbol} = nothing,
    outflow = nothing,
    snapshots = nothing,
    snapshot_file::Union{Nothing,AbstractString} = nothing,
    probes = (;),
)
    validate_problem(problem)
    topo = problem.mesh.topology
    series_tags(topo; surface, back)
    outflow_tags(topo, outflow)
    _refuse_line_snapshots(topo, snapshots, snapshot_file, probes)
    _refuse_prescribed_probes(correction isa PrescribedCorrection, probes)
    locate_probes(topo, reinterpret(Float64, problem.mesh.positions), probes)
    started = time()
    cp = setup(
        problem;
        energy_state,
        reltol,
        abstol,
        threshold,
        pressure_tolerance,
        use_ale,
        radiation_model,
        time_scale = dt,
        sources,
        deactivation,
        band,
        correction,
        lagrangian,
        closure,
        slip,
    )
    return integrate(
        cp;
        maxiters,
        dt,
        adaptive,
        dtmin,
        dtmax,
        saveat,
        callback,
        min_thickness,
        integrator_policy,
        progress,
        started,
        surface,
        back,
        outflow,
        snapshots,
        snapshot_file,
        probes,
    )
end

# Whether `u` has a nonzero mass of a component in a cell that does not hold it.
_holds_masked_mass(u, layout, ::Nothing) = false
_holds_masked_mass(u, layout::StateLayout, mask::ComponentMask) = any(
    !holds(mask, j, i) && !iszero(u[mass_index(layout, i, j)]) for
    i = 1:n_cells(layout), j = 1:n_components(layout)
)

"""
	integrate(cp::PreparedProblem; u0 = cp.u0, maxiters = 1_000_000,
	          dt = cp.problem.dt_initial, adaptive = true, dtmin = 1e-12,
	          dtmax = Inf, saveat = cp.problem.output_times, callback = nothing,
	          min_thickness = 1e-6, integrator_policy = default_policy(),
	          progress = false, started = time(), surface = nothing,
	          back = nothing, outflow = nothing, snapshots = nothing,
	          snapshot_file = nothing, probes = (;)) -> PyrolysisSolution

Integrate a set-up problem from the state `u0`, whose algebraic rows must be
consistent ([`consistent_state!`](@ref)), with the tolerances it was set up
with. The keywords are those of [`solve`](@ref); `started` is the time the
reported solve time counts from. An [`inadmissible`](@ref) `u0` is refused, and
so is one with mass of a component in a cell whose region does not hold it,
one outside the declared transport domain, or on a moving mesh of more than one
dimension one no thicker than `min_thickness` or with a cell about to fold
([`CORNER_FRACTION_LIMIT`](@ref)); a fixed-step solve,
which the domain test never sees, ends with `ReturnCode.Failure` at the
first accepted state that is inadmissible, and with
`ReturnCode.ConvergenceFailure` at the state before a step whose linear solve or
Newton iteration fails, which is not taken again. A solve that fails ends on the
last state it accepted. Every call starts with every cell live and, in the inventory
form, the caloric inversion from the set-up temperatures, so repeated
integrations of one problem are bit-identical; every sparse factorization of a mesh
of two or three dimensions holds the process's BLAS at one thread, so they do not
depend on its thread count either.
"""
integrate(cp::PreparedProblem; kwargs...) =
    _integrate(cp, Val(!(cp.def.setup.topology isa MeshTopology{1})); kwargs...)

# The integration with the outputs `observed` by the output observer at every
# accepted step (a mesh of more than one dimension), or reconstructed from the
# states the integrator saves (a line).
function _integrate(
    cp::PreparedProblem,
    ::Val{observed};
    u0::AbstractVector = cp.u0,
    maxiters::Int = 1_000_000,
    dt::Real = cp.problem.dt_initial,
    adaptive::Bool = true,
    dtmin::Real = 1e-12,
    dtmax::Real = Inf,
    saveat = cp.problem.output_times,
    callback = nothing,
    min_thickness::Real = 1e-6,
    integrator_policy::IntegratorPolicy = default_policy(),
    progress::Bool = false,
    started::Float64 = time(),
    surface::Union{Nothing,Symbol} = nothing,
    back::Union{Nothing,Symbol} = nothing,
    outflow = nothing,
    snapshots = nothing,
    snapshot_file::Union{Nothing,AbstractString} = nothing,
    probes = (;),
) where {observed}
    topo = cp.def.setup.topology
    series_tags(topo; surface, back)
    outflow_tags(topo, outflow)
    _refuse_line_snapshots(topo, snapshots, snapshot_file, probes)
    closure = cp.def.closure
    _refuse_prescribed_probes(
        closure isa BalanceRowClosure && closure.correction isa PrescribedCorrection,
        probes,
    )
    located = locate_probes(topo, cp.def.setup.reference.positions, probes)
    min_thickness > 0 ||
        throw(ArgumentError("min_thickness must be positive, got $min_thickness"))
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    layout = def.layout
    cells = cp.deactivation
    cells === nothing || reset_cells!(cells, layout)
    inadmissible(u0, layout, def.setup, cp.abstol) && throw(
        ArgumentError(
            "the initial state is inadmissible: a live component mass below its " *
            "tolerance, a live cell at or below absolute zero, or crossed nodes",
        ),
    )
    lengths = _column_ends(cp, topo)
    _refuse_thin_start(u0, layout, topo, min_thickness, lengths...)
    _holds_masked_mass(u0, layout, def.setup.mask) && throw(
        ArgumentError(
            "the initial state holds mass of a component in a cell whose region " *
            "does not hold it",
        ),
    )
    corr = _layer_correction(def)
    corr === nothing || reset_layer_times!(corr)
    copyto!(ws.T_warm, cp.T0)
    # Keyed on the topology's and the layout's types alone: both output paths of
    # one mesh integrate alike.
    policy = _resolved(integrator_policy, topo, layout)

    check = DomainCheck(cp)
    margin, cell = domain_margin(check, u0)
    margin < 0 && throw(
        ArgumentError(
            "the initial state leaves the declared transport domain in cell $cell",
        ),
    )
    rhs! = let check = check
        (du, u, p, t) -> begin
            right_hand_side!(du, check, u, t)
            return nothing
        end
    end
    evaluated! = let check = check
        (du, u, p, t) -> begin
            evaluate_right_hand_side!(du, check, u, t)
            return nothing
        end
    end
    J0 = jac_prototype(cj)
    jac! = let cj = cj, check = check
        (J, u, p, t) -> begin
            evaluate_jacobian!(J, check, cj, u, t)
            return nothing
        end
    end
    M = all(is_differential(layout)) ? I : mass_matrix(layout)
    enthalpy = energy_state(layout) isa EnthalpyState
    f = ODEFunction{true,FullSpecialize}(
        ErasedRHS(rhs!);
        mass_matrix = M,
        jac = ErasedJacobian{typeof(J0)}(jac!),
        tgrad = ErasedRHS(_time_derivative(enthalpy ? evaluated! : rhs!, cp)),
        jac_prototype = J0,
    )
    ode = ODEProblem(f, Vector{Float64}(u0), cp.problem.tspan)

    # The domain test and every callback reach the problem through
    # fixed-signature wrappers, so the integrator's type does not depend on it.
    out_of_domain = _DomainWrapper(check)
    monitor = check.monitor
    cap = NewtonCap()
    violation = _ViolationWrapper(
        let layout = layout, setup = def.setup, abstol = cp.abstol
            (u, t) -> begin
                v=_violation(u, layout, setup, abstol)
                v==0 || return v
                ds=_derived(check, u, t)
                ds===nothing && return -1
                return _porosity_out(check, ds, setup.gas) ||
                       _negative_gas_out(check, ds, setup.gas) ||
                       any(x->x<0, check.ws.contributions.surface_pressure_raw) ?
                       -1 : 0
            end
        end,
    )
    observer = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> _observe!(integrator, monitor, cap, policy, violation);
        save_positions = (false, false),
    )
    outcome = Ref(:none)
    thin = _thickness_termination(
        layout,
        def.setup.topology,
        Float64(min_thickness),
        outcome,
        lengths...,
    )
    folding = _folding_termination(layout, def.setup.topology, outcome)
    domain_end = _transport_domain_end(check, outcome)
    alignment_end = _misalignment_end(check, outcome)
    events = _deactivation_callback(cp, check, policy)
    layer_times = _layer_time_callback(cp, check, policy)
    recs, callback = _split_recorders(callback)
    bound = [_BoundRecorder(r, cp, _crossings(cp, check, min_thickness)) for r in recs]
    # The last accepted state, after every callback of its step; then the
    # conservation recorders' commits and the step's saved states read again
    # (`_resave_step!`).
    accepted = AcceptedState(copy(ode.u0), Float64(cp.problem.tspan[1]))
    start = MethodDerivative(ode.u0, _algebraic_rows(def, cp.T0))
    outputs =
        observed ?
        _OutputObserver(
            cp,
            saveat,
            snapshots,
            snapshot_file,
            surface,
            back,
            outflow,
            located,
        ) : nothing
    deactivations = cells === nothing ? DeactivationEvent[] : cells.events
    recorder = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> _record!(
            integrator,
            accepted,
            policy,
            bound,
            start,
            deactivations,
            outputs,
        );
        save_positions = (false, false),
    )
    observers = (
        map(b -> _reader(b, start), bound)...,
        (progress ? (_progress_observer(policy, cp.problem.tspan),) : ())...,
        (callback === nothing ? () : (_observing(callback, policy),))...,
    )
    callbacks = CallbackSet(
        observer,
        events...,
        layer_times...,
        thin...,
        folding...,
        domain_end,
        alignment_end,
        observers...,
        recorder,
    )

    pressure_norm=PressureErrorNorm(cp)
    integrator = SciMLBase.init(
        ode,
        policy.alg;
        abstol = cp.abstol,
        reltol = cp.reltol,
        maxiters,
        dtmin = Float64(dtmin),
        dtmax = Float64(dtmax),
        dt = Float64(dt),
        adaptive,
        _saving(outputs, saveat)...,
        callback = callbacks,
        isoutofdomain = out_of_domain,
        internalnorm = ErasedPressureNorm(pressure_norm.callback),
        initializealg = NoInit(),
        save_end = true,
    )
    # The integrator takes a copy; an event's permutation reaches it through
    # this one array.
    integrator.opts.abstol = cp.abstol
    bind_pressure_norm!(pressure_norm, integrator)
    bind_error_test!(check, integrator)
    bind_tolerances!(integrator, cp.abstol)
    bind_mesh_unknowns!(integrator, layout)
    _start!(outputs, ode.u0, ode.tspan[1])
    raw = SciMLBase.solve!(integrator)
    monitor.cold == 0 ||
        @warn "solve(): stopped at t = $(raw.t[end]): the last proposed state, at t = $(monitor.cold_t), takes cell $(monitor.cold) to or below absolute zero"
    SciMLBase.successful_retcode(raw.retcode) ||
        !(monitor.transport_t >= accepted.t) ||
        @warn "solve(): stopped at t = $(raw.t[end]): a proposal after the last accepted state, at t = $(monitor.transport_t), raised $(monitor.transport_message)"
    # A domain outcome the integrator ran into without the test giving up (the
    # step reached `dtmin` first) is the reason the solve stopped: name it.
    SciMLBase.successful_retcode(raw.retcode) ||
        monitor.failed ||
        monitor.outcome === :none ||
        @warn "solve(): stopped at t = $(raw.t[end]): the domain test rejected the proposals after the last accepted state, $(monitor.outcome): $(monitor.message)"
    # A solve its controller stopped saves its last proposal, which it
    # rejected, at the last accepted time: report the accepted state there.
    SciMLBase.successful_retcode(raw.retcode) ||
        raw.t[end] != accepted.t ||
        copyto!(raw.u[end], accepted.u)
    _finish!(outputs, raw.t[end], raw.u[end])
    elapsed = time() - started
    s = raw.stats
    products, wholes = _split_counts(integrator)
    stats = SolverStatistics(
        accepted = s.naccept,
        rejected = _rejected_steps(integrator),
        rhs_evaluations = check.evaluations[],
        jacobians = s.njacs,
        linear_solves = s.nsolve,
        nonlinear_failures = s.nnonlinconvfail,
        domain_rejections = check.monitor.rejections,
        transport_rejections = check.monitor.transport,
        pressure_error_evaluations = pressure_norm.evaluations[],
        largest_constraint_residual = check.monitor.largest,
        invocations = cells === nothing || isempty(cells.events) ? 0 :
                      last(cells.events).invocation,
        linear_products = products,
        whole_factorizations = wholes,
    )
    ended = monitor.outcome === :none ? outcome[] : monitor.outcome
    outputs === nothing && return PyrolysisSolution(
        cp.problem,
        raw.t,
        raw.u,
        def,
        ws,
        Symbol(raw.retcode),
        elapsed,
        stats,
        raw;
        deactivation = cells,
        outcome = ended,
        surface,
        back,
        outflow,
    )
    return _observed_solution(outputs, cp, raw, cells, ended, elapsed, stats)
end

# The steps the integrator attempted less those it accepted and those whose Newton
# iteration failed (`nonlinear_failures`): the ones its error test and the domain test
# refused, which it counts itself (`nreject`), and the ones a method without a Newton
# iteration refused on a failed linear solve, which it does not count. Its loop numbers
# a step before the error check that can end the solve, so a solve ended there, whose
# time stops are still ahead, has numbered one step it did not attempt.
function _rejected_steps(integrator)
    attempted = integrator.iter - !isempty(integrator.opts.tstops)
    stats = integrator.stats
    return attempted - stats.naccept - stats.nnonlinconvfail
end

# The solution the output observer kept: its series at the output times, its
# snapshots, and none of a line's fields.
function _observed_solution(o::_OutputObserver, cp, raw, cells, outcome, elapsed, stats)
    n = length(o.t)
    series = Outputs._resized(o.series, o.ctx, o.def.setup.material, n, n)
    return Outputs._solution(
        cp.problem,
        o.t,
        series,
        zeros(0, 0),
        zeros(0, 0, 0),
        zeros(0, 0, 0),
        zeros(0, 0),
        zeros(0, 0),
        zeros(0, 0),
        o.ctx.surface,
        o.ctx.back,
        cells,
        cells === nothing || cells.outcome[] === :none ? outcome : cells.outcome[],
        Symbol(raw.retcode),
        elapsed,
        stats,
        raw,
        cp.def;
        snapshots = o.store,
        probes = o.ctx.probes,
    )
end

# A line keeps its fields at the saved times: it takes no snapshot schedule
# and no probes.
_refuse_line_snapshots(::MeshTopology, snapshots, file, probes) = nothing
function _refuse_line_snapshots(::MeshTopology{1}, snapshots, file, probes)
    for (name, given) in (
        ("snapshots", snapshots !== nothing),
        ("snapshot_file", file !== nothing),
        ("probes", !isempty(probes)),
    )
        given && throw(
            ArgumentError(
                "$name is refused on a line, whose solution holds its fields at every " *
                "saved time (saveat)",
            ),
        )
    end
    return nothing
end

# A probe's cell follows the solid; a prescribed mesh velocity moves the mesh
# over a solid at rest.
_refuse_prescribed_probes(prescribed::Bool, probes) =
    prescribed &&
    !isempty(probes) &&
    throw(
        ArgumentError(
            "probes is refused under a prescribed mesh velocity, which moves the mesh " *
            "over a solid at rest: a cell does not follow the material point",
        ),
    )

# Whether the residual of `cp` can read the time: through its boundary
# conditions, its external sources or a prescribed mesh velocity.
function _reads_time(cp::PreparedProblem)
    closure = cp.def.closure
    return !(cp.def.sources isa NoSources) ||
           (closure isa BalanceRowClosure && closure.correction isa PrescribedCorrection) ||
           reads_time(cp.problem.bc_set)
end

# The step of the difference in time, relative to the time and at least itself.
const TIME_STEP = sqrt(eps(Float64))

# The signed step of the difference at `t`, inside the time span: forward, backward
# where the forward point lies beyond the span's end, and to the farther end of a
# span too short for either.
function _time_step(t, t_start, t_end)
    step = max(TIME_STEP * abs(t), TIME_STEP)
    t + step <= t_end && return step
    t - step >= t_start && return -step
    return t_end - t >= t - t_start ? t_end - t : t_start - t
end

# The derivative of `rhs!` in time, which a Rosenbrock method reads on every
# step. A residual that does not read the time has exactly zero; any other takes
# the difference of [`_time_step`](@ref). The caloric inversion's result depends by
# a few ulps on the temperatures it starts from, and that round-off over the step
# would read as a time derivative, so both residuals start from the same
# temperatures and leave them as they were. In the enthalpy form `rhs!` must
# evaluate: a residual the domain test remembers started from others.
function _time_derivative(rhs!, cp::PreparedProblem)
    _reads_time(cp) || return (dT, u, p, t) -> begin
        fill!(dT, 0.0)
        return nothing
    end
    ahead, here = zeros(length(cp.u0)), zeros(length(cp.u0))
    t_start, t_end = cp.problem.tspan
    warm_start, saved = cp.ws.T_warm, copy(cp.ws.T_warm)
    return (dT, u, p, t) -> begin
        h = _time_step(t, t_start, t_end)
        copyto!(saved, warm_start)
        rhs!(ahead, u, p, t + h)
        copyto!(warm_start, saved)
        rhs!(here, u, p, t)
        copyto!(warm_start, saved)
        @. dT = (ahead - here) / h
        return nothing
    end
end

"""
	FAILURE_MEMORY_GROWTH, FAILURE_MEMORY_STEPS

After an accepted step whose nonlinear solves needed retries, the proposed
step stays at or below `FAILURE_MEMORY_GROWTH` times that step for the next
`FAILURE_MEMORY_STEPS` accepted steps.
"""
const FAILURE_MEMORY_GROWTH = 1.25
const FAILURE_MEMORY_STEPS = 20

# The Newton-failure step cap: failures seen so far, accepted steps the cap
# still holds, and the cap.
mutable struct NewtonCap
    failures::Int
    hold::Int
    cap::Float64
end

NewtonCap() = NewtonCap(0, 0, Inf)

const _DomainWrapper = FunctionWrapper{Bool,Tuple{_StateVector,NullParameters,Float64}}
const _ViolationWrapper = FunctionWrapper{Int,Tuple{_StateVector,Float64}}

# The last state the integrator accepted and its time, recorded by a
# read-only observer after every other callback of the step.
mutable struct AcceptedState
    u::Vector{Float64}
    t::Float64
end

function _record!(
    integrator,
    accepted::AcceptedState,
    policy,
    bound,
    start::MethodDerivative,
    deactivations::Vector{DeactivationEvent},
    outputs,
)
    copyto!(accepted.u, integrator.u)
    accepted.t = integrator.t
    for b in bound
        _commit_step!(b, integrator)
    end
    _observe_outputs!(outputs, integrator, start, length(deactivations))
    _resave_step!(integrator, start, length(deactivations))
    apply_observer_flag!(integrator, policy)
    return nothing
end

# The conditions of the events that can end a step before its end: the
# transport domain's margin, the deactivation's threshold margin, the layer
# times' activation margin, the thickness stop's margin and the validity
# margin of a moving mesh of more than one dimension.
function _crossings(cp::PreparedProblem, check::DomainCheck, min_thickness::Real)
    layout = cp.def.layout
    cells = cp.deactivation
    out = _ScalarWrapper[_ScalarWrapper(u -> _domain_end_margin(check, u))]
    cells === nothing || push!(out, _ScalarWrapper(u -> threshold_margin(cells, layout, u)))
    corr = _layer_correction(cp.def)
    if corr !== nothing
        reference = cp.def.setup.reference
        push!(out, _ScalarWrapper(u -> layer_time_margin(corr, layout, reference, u)))
    end
    topo = cp.def.setup.topology
    is_moving(layout) && push!(
        out,
        _thickness_margin(layout, topo, Float64(min_thickness), _column_ends(cp, topo)...),
    )
    append!(out, _folding_margins(layout, topo))
    return out
end

"""
	CORNER_FRACTION_LIMIT

The corner fraction of a cell ([`corner_fraction`](@ref Pyrolysis.Meshes.corner_fraction))
at which a solve on a moving mesh of more than one dimension ends, before the
cell's map is singular at the corner: `0.05`. A mesh that starts with a live cell
at or below it is refused.
"""
const CORNER_FRACTION_LIMIT = 0.05

"""
	DROPPED_CONDUCTANCE_LIMIT

The share of a face's gas conductance along the grain that the two-point flux
leaves out ([`Kernels.dropped_conductance`](@ref)) at which a solve with gas
transport on a moving mesh of two dimensions ends: `0.3`, which a material that
conducts alike in every direction reaches on rows tilted by 17°, a grain along
rows whose conductance across it is a tenth of that along it at 72°, and one
whose conductance across it is ten times that along it at 1.7°. It limits what
the flux leaves out and is no bound on the flux's error.
"""
const DROPPED_CONDUCTANCE_LIMIT = 0.3

"""
	ROW_ALTERNATION_LIMIT

The alternation of a mesh's rows from one column to the next
([`row_alternation`](@ref Pyrolysis.Meshes.row_alternation)) at which a solve with
gas transport on a moving mesh of two dimensions ends: `0.2`, which rows that
zigzag by a slope of 0.2 (11.3°) reach, whatever the material's conductances. The
error of the two-point flux on such rows follows their slope, and the conductance
it leaves out does not show it. It limits the zigzag and is no bound on the
flux's error.
"""
const ROW_ALTERNATION_LIMIT = 0.2

# The validity margin of a moving mesh of more than one dimension: the smallest
# corner fraction of the live cells less its limit, positive while every live cell
# stays clear of folding by that limit. None on a line, whose cells have one
# determinant, or on a fixed mesh.
_folding_margins(layout::StateLayout, ::MeshTopology{1}) = ()
_folding_margins(layout::StateLayout, topo::MeshTopology) =
    is_moving(layout) ?
    (
        _ScalarWrapper(
            u -> least_corner_fraction(u, layout, topo)[1] - CORNER_FRACTION_LIMIT,
        ),
    ) : ()

"""
	least_corner_fraction(u, layout, topology) -> (fraction, cell)

The smallest corner fraction of the live cells of the state `u` of a moving mesh
([`corner_fraction`](@ref Pyrolysis.Meshes.corner_fraction)) and the first cell
that has it.
"""
function least_corner_fraction(u, layout::StateLayout, topo::MeshTopology)
    least, cell = Inf, 0
    @inbounds for i = 1:n_cells(layout)
        layout.mask[energy_index(layout, i)] || continue
        q = corner_fraction(_state_corners(u, layout, topo, i))
        q >= least || ((least, cell) = (q, i))
    end
    return least, cell
end

"""
	ColumnEnds{D}

The lines of nodes along a mesh's columns ([`node_lines`](@ref
Pyrolysis.Meshes.node_lines)) as the thickness stop reads them: each line's first and
last node, their boundary tags and the unit vector from the first to the last at the
reference positions.
"""
struct ColumnEnds{D}
    nodes::Vector{NTuple{2,Int}}
    tags::Vector{NTuple{2,Symbol}}
    direction::Vector{SVector{D,Float64}}
end

# What the thickness stop reads beside the state, as trailing arguments: nothing on a
# line, whose thickness is its own; on a mesh of more dimensions the lines of nodes
# along its columns, or `nothing` on one that declares none or does not move.
_column_ends(cp::PreparedProblem, ::MeshTopology{1}) = ()
function _column_ends(cp::PreparedProblem, topo::MeshTopology{D}) where {D}
    (is_fixed(topo) || topo.columns === nothing) && return (nothing,)
    positions = cp.problem.mesh.positions
    at_rest = nodes_at_rest(cp.def.closure, topo)
    (; lines, tags) = node_lines(topo, positions; at_rest)
    chords = [positions[line[end]] - positions[line[1]] for line in lines]
    return (
        ColumnEnds{D}(
            [(line[1], line[end]) for line in lines],
            tags,
            [chord / norm(chord) for chord in chords],
        ),
    )
end

# The length along its column of line `l` of `ends` in the state `u`: the chord
# between the line's end nodes along its reference direction. Every cell of a mesh
# of more dimensions lives through a solve (`setup` keeps deactivation to a line),
# so the line's ends are the body's.
@inline function _line_length(u, layout::StateLayout, ends::ColumnEnds{D}, l::Int) where {D}
    first_node, last_node = ends.nodes[l]
    chord = SVector{D}(
        ntuple(Val(D)) do k
            u[position_index(layout, last_node, k)] - u[position_index(layout, first_node, k)]
        end,
    )
    return dot(chord, ends.direction[l])
end

# The shortest line of nodes along a mesh's columns, or its thinnest live cell where it
# declares none: the length, and its name in a message.
_least_thickness(u, layout, topo, ::Nothing) = _thinnest_extent(u, layout, topo)
_least_thickness(u, layout, topo, ends::ColumnEnds) =
    minimum(l -> _line_length(u, layout, ends, l), eachindex(ends.nodes))
function _thinnest(u, layout, topo, ::Nothing)
    e, i = thinnest_cell(u, layout, topo)
    return e, "cell $i", "across"
end
function _thinnest(u, layout, topo, ends::ColumnEnds)
    e, l = findmin(l -> _line_length(u, layout, ends, l), eachindex(ends.nodes))
    return e, _line_name(ends.nodes[l], ends.tags[l]), "long"
end

# The thickness stop's margin: on a line the distance from the first node to
# the outermost live one less `min_thickness`; on a mesh of more dimensions
# the least length of its columns, or extent of its live cells where it declares
# none, less `min_thickness` (`_least_thickness`).
function _thickness_margin(layout::StateLayout, ::MeshTopology{1}, h::Float64)
    bottom = position_index(layout, 1)
    return _ScalarWrapper(
        u -> u[position_index(layout, _top_live_node(layout))] - u[bottom] - h,
    )
end
_thickness_margin(layout::StateLayout, topo::MeshTopology, h::Float64, ends) =
    _ScalarWrapper(u -> _least_thickness(u, layout, topo, ends) - h)

# The smallest extent of cell `i` of the state `u` of a moving mesh.
@inline _least_extent(u, layout, topo, i) =
    minimum(cell_extents(_state_corners(u, layout, topo, i)))

# The smallest extent of the live cells of the state `u` of a moving mesh.
function _thinnest_extent(u, layout::StateLayout, topo::MeshTopology)
    e = Inf
    @inbounds for i = 1:n_cells(layout)
        layout.mask[energy_index(layout, i)] || continue
        e = min(e, _least_extent(u, layout, topo, i))
    end
    return e
end

"""
	thinnest_cell(u, layout, topology) -> (extent, cell)

The smallest extent of the live cells of the state `u` of a moving mesh of
more than one dimension ([`cell_extents`](@ref Pyrolysis.Meshes.cell_extents)
at the cell's corners, its smallest component) and the cell: the lowest
index among the cells within an ulp of it.
"""
function thinnest_cell(u, layout::StateLayout, topo::MeshTopology)
    e = _thinnest_extent(u, layout, topo)
    @inbounds for i = 1:n_cells(layout)
        layout.mask[energy_index(layout, i)] || continue
        _least_extent(u, layout, topo, i) <= e + eps(e) && return e, i
    end
    return e, 0
end

# Zero for an admissible state, the gases in the pores apart; otherwise the first
# live cell at or below absolute zero, or -1 when the state is inadmissible otherwise.
function _violation(u, layout, setup, abstol)
    inadmissible(u, layout, setup, abstol; pore_gas = false) || return 0
    cold = below_absolute_zero(u, layout, setup)
    return cold == 0 ? -1 : cold
end

# The per-step observer: the largest constraint residual of the accepted
# states, the end of the solve once the domain test gave up or a fixed step
# left the physical domain, the step cap after a Newton failure, then the
# policy's flag rule. The domain test runs on adaptive steps only, so a
# fixed-step solve records no residual and its accepted states are held to
# admissibility here, a state whose residual raises a transport failure being
# inadmissible. A fixed step whose linear solve fails is not accepted: the
# integrator ends the solve before it.
function _observe!(integrator, m::ConstraintMonitor, cap::NewtonCap, policy, violation)
    m.largest = max(m.largest, m.last)
    if !integrator.opts.adaptive
        v = violation(integrator.u, integrator.t)
        if v != 0
            m.failed = true
            m.message =
                "the fixed step accepted at t = $(integrator.t) is inadmissible" *
                (v > 0 ? ": cell $v is at or below absolute zero" : "")
        end
    end
    if m.failed
        @warn "solve(): $(m.message)"
        terminate!(integrator, ReturnCode.Failure)
        return nothing
    end
    cap_step!(integrator, cap)
    apply_observer_flag!(integrator, policy)
    return nothing
end

# A user callback as a read-only observer. The integrator raises the
# derivative-discontinuity flag before each discrete callback's `affect!` and
# folds every callback's own verdict whatever their order, so the policy's
# flag rule runs inside the user's `affect!`, after it.
_observing(callback, policy) = callback
_observing(callback::CallbackSet, policy) = CallbackSet(
    callback.continuous_callbacks...,
    map(c -> _observing(c, policy), callback.discrete_callbacks)...,
)
function _observing(callback::DiscreteCallback, policy)
    affect! = callback.affect!
    return DiscreteCallback(
        callback.condition,
        integrator -> begin
            affect!(integrator)
            apply_observer_flag!(integrator, policy)
            return nothing
        end;
        initialize = callback.initialize,
        finalize = callback.finalize,
        save_positions = Tuple(callback.save_positions),
        initializealg = callback.initializealg,
    )
end

"""
	cap_step!(integrator, cap::NewtonCap)

The Newton-failure step cap, applied after an accepted step: when the step's
nonlinear solves needed retries, the proposed step is held at or below
[`FAILURE_MEMORY_GROWTH`](@ref) times that step for the next
[`FAILURE_MEMORY_STEPS`](@ref FAILURE_MEMORY_GROWTH) accepted steps, then released.
"""
function cap_step!(integrator, cap::NewtonCap)
    failures = integrator.stats.nnonlinconvfail
    if failures > cap.failures
        cap.failures = failures
        cap.cap = FAILURE_MEMORY_GROWTH * (integrator.t - integrator.tprev)
        cap.hold = FAILURE_MEMORY_STEPS
    elseif cap.hold > 0
        cap.hold -= 1
        cap.hold == 0 && (cap.cap = Inf)
    end
    get_proposed_dt(integrator) > cap.cap && set_proposed_dt!(integrator, cap.cap)
    return nothing
end

# The solve's end when a moving mesh thins below `min_thickness`, with the
# outcome `:min_thickness`: on a line the distance from the first node to the
# outermost live one; on a mesh of more dimensions the length of its shortest
# column, or the smallest extent of a live cell where it declares none, at the
# first root of its margin inside a step where it turns negative, read at the
# step's ends only, with a warning naming the line of nodes or the cell.
function _thickness_termination(
    layout::StateLayout,
    ::MeshTopology{1},
    min_thickness::Float64,
    outcome::Base.RefValue{Symbol},
)
    is_moving(layout) || return ()
    bottom = position_index(layout, 1)
    thickness = FunctionWrapper{Float64,Tuple{_StateVector}}(
        u -> u[position_index(layout, _top_live_node(layout))] - u[bottom],
    )
    return (
        ContinuousCallback(
            (u, t, integrator) -> thickness(u) - min_thickness,
            integrator -> begin
                outcome[] = :min_thickness
                terminate!(integrator)
            end;
            save_positions = (false, false),
        ),
    )
end

function _thickness_termination(
    layout::StateLayout,
    topo::MeshTopology,
    min_thickness::Float64,
    outcome::Base.RefValue{Symbol},
    ends,
)
    is_moving(layout) || return ()
    margin = _thickness_margin(layout, topo, min_thickness, ends)
    stop = FunctionWrapper{Nothing,Tuple{_StateVector,Float64}}(
        (u, t) -> begin
            e, name, size = _thinnest(u, layout, topo, ends)
            @warn "solve(): the solve ends at t = $t, where $name is $e m $size, " *
                  "at min_thickness = $min_thickness m (:min_thickness)"
            outcome[] = :min_thickness
            return nothing
        end,
    )
    return (
        ContinuousCallback(
            (u, t, integrator) -> margin(u),
            nothing;
            affect_neg! = integrator -> begin
                stop(integrator.u, integrator.t)
                terminate!(integrator)
            end,
            rootfind = SciMLBase.LeftRootFind,
            interp_points = 0,
            save_positions = (false, false),
        ),
    )
end

# The solve's end where a live cell of a moving mesh of more than one dimension
# comes within `CORNER_FRACTION_LIMIT` of folding at a corner: at the first root of
# the validity margin inside the step where it turns negative, with the outcome
# `:invalid_cell` and a warning naming the cell. Read at the end of every accepted
# step, it is also the assertion that the mesh of an accepted state is valid.
function _folding_termination(
    layout::StateLayout,
    topo::MeshTopology,
    outcome::Base.RefValue{Symbol},
)
    margins = _folding_margins(layout, topo)
    isempty(margins) && return ()
    margin = only(margins)
    stop = FunctionWrapper{Nothing,Tuple{_StateVector,Float64}}(
        (u, t) -> begin
            q, i = least_corner_fraction(u, layout, topo)
            @warn "solve(): the solve ends at t = $t, where cell $i is about to fold: " *
                  "the Jacobian of its map at a corner is $q of its mean over the " *
                  "corners (:invalid_cell)"
            outcome[] = :invalid_cell
            return nothing
        end,
    )
    return (
        ContinuousCallback(
            (u, t, integrator) -> margin(u),
            nothing;
            affect_neg! = integrator -> begin
                stop(integrator.u, integrator.t)
                terminate!(integrator)
            end,
            rootfind = SciMLBase.LeftRootFind,
            interp_points = 0,
            save_positions = (false, false),
        ),
    )
end

# A mesh of more than one dimension starts with every column longer, or every live
# cell thicker where it declares none, than `min_thickness`, so its stop is a
# crossing from above; a line's stop is the line's own. Nor may a live cell start
# at or below the corner fraction the folding stop ends on.
_refuse_thin_start(u0, layout, ::MeshTopology{1}, min_thickness) = nothing
function _refuse_thin_start(u0, layout, topo::MeshTopology, min_thickness, ends)
    is_moving(layout) || return nothing
    e, name, size = _thinnest(u0, layout, topo, ends)
    e > min_thickness || throw(
        ArgumentError(
            "$name is $e m $size at the start, not more than min_thickness = " *
            "$min_thickness m",
        ),
    )
    q, i = least_corner_fraction(u0, layout, topo)
    q > CORNER_FRACTION_LIMIT || throw(
        ArgumentError(
            "cell $i starts about to fold: the Jacobian of its map at a corner is $q of " *
            "its mean over the corners, not more than $CORNER_FRACTION_LIMIT",
        ),
    )
    return nothing
end

# The solve's end where a live cell reaches the end of the declared transport
# domain: at a root of the smallest margin inside the step where it turns
# negative ([`transport_margin`](@ref)), on the side inside the domain, with the
# outcome of the model (`:matrix_exhausted` without an endpoint,
# `:unsupported_endpoint_occupancy` with one) and a warning naming the cell. The
# margin is read at the step's ends only, as the domain test reads its
# proposals, and those reads cost no evaluation ([`domain_margin`](@ref)).
# Without gas transport the margin is infinite and the event never fires; the
# callback's types are the same either way.
function _transport_domain_end(check::DomainCheck, outcome::Base.RefValue{Symbol})
    margin = _ScalarWrapper(u -> _domain_end_margin(check, u))
    stop = FunctionWrapper{Nothing,Tuple{_StateVector,Float64}}(
        (u, t) -> begin
            outcome[] = _report_transport_domain_end(check, u, t)
            return nothing
        end,
    )
    return ContinuousCallback(
        (u, t, integrator) -> margin(u),
        nothing;
        affect_neg! = integrator -> begin
            stop(integrator.u, integrator.t)
            terminate!(integrator)
        end,
        rootfind = SciMLBase.LeftRootFind,
        interp_points = 0,
        save_positions = (false, false),
    )
end

# The solve's end where the K-orthogonality defect of the gas transport, which
# `setup` held to its tolerance at the start, exceeds it at an accepted state:
# outcome `:misaligned`, with a warning naming the face and the angle. The
# defect is read only where the direction of the flux depends on the state
# (`steady_direction`, on a fixed mesh of more than one dimension; a moving
# one's end is `_tilt_end`'s); elsewhere the condition is a constant and the
# callback's types are the same either way.
const _MisalignedWrapper = FunctionWrapper{Bool,Tuple{_StateVector,Float64}}
function _misalignment_end(check::DomainCheck, outcome::Base.RefValue{Symbol})
    def = check.def
    topo = def.setup.topology
    kernel = find_kernel(GasTransportKernel, def.kernels)
    boundary = find_kernel(ThermalBoundaryKernel, def.kernels)
    _watches_tilt(kernel, def.layout, topo) &&
        return _tilt_end(check, kernel, boundary, outcome)
    watched =
        kernel !== nothing &&
        !(topo isa MeshTopology{1}) &&
        !steady_direction(kernel, check.ws.derived.geometry, topo)
    exchanging = watched ? exchanging_faces(boundary, topo) : Bool[]
    misaligned = _MisalignedWrapper(
        (u, t) -> begin
            watched || return false
            ds = derive!(check.mapped, u, def.layout, def.setup)
            r = gas_orthogonality(kernel, ds, topo; exchanging)
            r.largest > GAS_ORTHOGONALITY_TOLERANCE || return false
            outcome[] = :misaligned
            @warn "solve(): the solve ends at t = $t, where the gas transport's flux " *
                  "direction lies $(round(rad2deg(r.largest); sigdigits = 4))° off the " *
                  "line of the two-point flux at the face $(r.face) (:misaligned; at " *
                  "most 1° is accepted)"
            return true
        end,
    )
    return DiscreteCallback(
        (u, t, integrator) -> misaligned(u, t),
        terminate!;
        save_positions = (false, false),
    )
end

# On a moving mesh of two dimensions with gas transport the cells are material,
# so a grain `setup` found on the mesh lines stays on them, and what the solve
# watches is what the mesh's motion makes the two-point flux leave out. It ends
# with outcome `:misaligned` at the first accepted state where the dropped
# conductance ([`dropped_conductance`](@ref)) passes `dropped_limit`, with a
# warning naming the face, the share and the tilt, or where the rows alternate
# from one column to the next ([`row_alternation`](@ref)) by more than
# `alternation_limit`, with a warning naming the face, the alternation and the
# limit. Such a mesh declares its columns: `setup` takes gas on a moving one
# under the column closure alone. The row faces are built once, from the
# reference positions of the definition's set-up.
_watches_tilt(kernel, layout, ::MeshTopology{1}) = false
_watches_tilt(kernel, layout, ::MeshTopology) = kernel !== nothing && is_moving(layout)
function _tilt_end(
    check::DomainCheck,
    kernel::GasTransportKernel,
    boundary,
    outcome::Base.RefValue{Symbol};
    dropped_limit::Real = DROPPED_CONDUCTANCE_LIMIT,
    alternation_limit::Real = ROW_ALTERNATION_LIMIT,
)
    def = check.def
    topo = def.setup.topology
    exchanging = exchanging_faces(boundary, topo)
    rows = _reference_rows(topo, def.setup.reference)
    dropped, alternation = Float64(dropped_limit), Float64(alternation_limit)
    tilted = _MisalignedWrapper(
        (u, t) -> begin
            ds = derive!(check.mapped, u, def.layout, def.setup)
            r = dropped_conductance(kernel, ds, topo; exchanging)
            if r.largest > dropped
                outcome[] = :misaligned
                @warn "solve(): the solve ends at t = $t, where the two-point flux " *
                      "leaves out $(round(r.largest; sigdigits = 4)) of the gas " *
                      "conductance along the grain at the face $(r.face) (its row " *
                      "tilted by $(round(rad2deg(r.tilt); sigdigits = 4))°): :misaligned"
                return true
            end
            a = row_alternation(rows, ds.geometry.face_normal)
            a.largest > alternation || return false
            outcome[] = :misaligned
            @warn "solve(): the solve ends at t = $t, where the mesh's rows alternate " *
                  "from one column to the next by a slope of " *
                  "$(round(a.largest; sigdigits = 4)) at the face $(a.face) (at most " *
                  "$alternation is accepted): :misaligned"
            return true
        end,
    )
    return DiscreteCallback(
        (u, t, integrator) -> tilted(u, t),
        terminate!;
        save_positions = (false, false),
    )
end

# The faces across the columns of `topo` with their normals at the reference
# positions.
function _reference_rows(topo::MeshTopology, reference::CellReference)
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reference.positions, reference.cross_section, topo)
    return row_faces(topo, g.node_position, g.face_normal)
end

# The margin the transport domain's event locates its root on. A cell exactly at
# the domain's end is inside it (`transport_domain`); the event sees a crossing
# only from a positive margin, so such a cell reads the smallest positive one.
function _domain_end_margin(check::DomainCheck, u)
    margin = first(domain_margin(check, u))
    return iszero(margin) ? floatmin(Float64) : margin
end

# The outcome of a solve that reached the end of the transport domain at
# `(u, t)`, warned with the cell and its occupancies.
_report_transport_domain_end(check::DomainCheck, u, t) =
    _report_transport_domain_end(check, check.def.setup.gas, u, t)
_report_transport_domain_end(check::DomainCheck, ::NoGasTransport, u, t) = :none
function _report_transport_domain_end(check::DomainCheck, model::GasTransport, u, t)
    ds = derive!(check.mapped, u, check.def.layout, check.def.setup)
    i = last(transport_margin(check, ds, model))
    domain = _cell_transport_domain(check, ds, i)
    endpoint = model.endpoint
    outcome, supported = if endpoint === nothing
        :matrix_exhausted, "blend[2] = $(model.blend[2])"
    else
        :unsupported_endpoint_occupancy,
        "blend[2] = $(model.blend[2]) and the endpoint's max_skeletal_occupancy = " *
        "$(endpoint.max_skeletal_occupancy)"
    end
    @warn "solve(): the solve ends at t = $t, where cell $i leaves its transport domain " *
          "($outcome): matrix occupancy $(domain.q) and skeletal occupancy " *
          "$(domain.skeletal), against $supported"
    return outcome
end

# The transport domain of cell `i` of the derived state `ds`, along the material
# whose margin to the domain's end is the smallest there.
function _cell_transport_domain(check::DomainCheck, ds::DerivedState{NC}, i::Int) where {NC}
    ξ = ntuple(j -> ds.m[j, i] / ds.V[i], Val(NC))
    domains = map(material -> transport_domain(ξ, ds.T[i], material), check.materials)
    return domains[argmin(map(d -> _domain_margin(d, check.def.setup.gas), domains))]
end

# The outermost node whose rows are live.
function _top_live_node(layout::StateLayout)
    for nd = n_nodes(layout):-1:1
        layout.mask[position_index(layout, nd)] && return nd
    end
    return 1
end

# The deactivation event: at the first root of the smallest threshold margin
# inside the step, or at the end of a step on which a live cell fell below the
# threshold (the safety net), one pass of `deactivate!` (at a root with the
# threshold widened by the relative tolerance, the mass rows' error scale
# there), then the consistent
# sweep of the algebraic rows, the admissibility of the result (a merge's
# receiver against its own mass tolerances, those the domain test applies to
# the proposals after the event, a pore gas apart, whose negative inventory
# over the mesh a transfer does not raise, and inside the transport domain,
# whose event sees only a crossing), and the policy's restart step. A
# sweep that leaves a velocity row above round-off or an inadmissible result
# ends the solve with `ReturnCode.Failure`. The margin is tested for downward
# crossings, and location takes a cell at its first crossing, so a cell under
# a correction that would have recovered by the step's end goes there; only
# the end-of-step net, which sees the step's end alone, misses a dip and
# recovery inside one step.
function _deactivation_callback(cp::PreparedProblem, check::DomainCheck, policy)
    cells = cp.deactivation
    cells === nothing && return ()
    def, ws = cp.def, cp.ws
    layout = def.layout
    has_event = FunctionWrapper{Bool,Tuple{_StateVector}}(u -> any_below(cells, layout, u))
    # Deactivates in place with the threshold widened by `slack` and returns
    # `:transferred`, `:burned_out`, `:interior`, `:inconsistent` when the
    # sweep leaves a velocity row above round-off, or `:inadmissible` when the
    # result is not admissible, a result whose sweep or residual raises a
    # transport failure among them. A void found after a merge ends on the sweep
    # of what was merged.
    deactivate = FunctionWrapper{Symbol,Tuple{_StateVector,Float64,Float64}}(
        (u, t, slack) -> begin
            made = length(cells.events)
            status = deactivate!(u, cells, def, t; slack)
            forget!(check)
            status === :transferred ||
                (status === :interior && length(cells.events) > made) ||
                return status
            left = try
                _consistent_algebraic!(u, def, ws, t)
            catch failure
                failure isa TransportFailure || rethrow()
                _transport_failed!(check.monitor, failure, t)
                return :inadmissible
            end
            left === nothing || return :inconsistent
            inadmissible(u, layout, def.setup, check.abstol; pore_gas = false) &&
                return :inadmissible
            ds = _derived(check, u, t)
            ds === nothing && return :inadmissible
            _porosity_out(check, ds, def.setup.gas) && return :inadmissible
            first(check.margin[]) < 0 && return :inadmissible
            return status
        end,
    )
    # Whether the solve has met an interior void (the located event and the
    # end-of-step net can both see one), and the cell below its threshold there.
    void_seen = FunctionWrapper{Bool,Tuple{}}(() -> cells.outcome[] === :interior)
    void_cell = FunctionWrapper{Int,Tuple{_StateVector,Float64}}(
        (u, slack) -> something(
            findfirst(i -> below_threshold(cells, layout, u, i; slack), 1:n_cells(layout)),
            0,
        ),
    )
    function affect!(integrator, slack::Float64)
        seen = void_seen()
        status = deactivate(integrator.u, integrator.t, slack)
        if status === :inadmissible
            @warn "solve(): the state after deactivating cell(s) at t = $(integrator.t) is inadmissible"
            terminate!(integrator, ReturnCode.Failure)
        elseif status === :inconsistent
            @warn "solve(): no consistent node velocities after deactivating cell(s) at t = $(integrator.t)"
            terminate!(integrator, ReturnCode.Failure)
        elseif status === :interior
            seen ||
                @warn "solve(): cell $(void_cell(integrator.u, slack)) is below its threshold beneath live cells it cannot leave through at t = $(integrator.t); the solve ends with outcome :interior"
            terminate!(integrator)
        elseif status !== :transferred
            terminate!(integrator)
        elseif policy.restart === :forced_dt
            set_proposed_dt!(integrator, policy.restart_dt)
        elseif policy.restart === :heuristic
            auto_dt_reset!(integrator)
            set_proposed_dt!(integrator, integrator.dt)
        end
        return nothing
    end
    safety_net = DiscreteCallback(
        (u, t, integrator) -> has_event(u),
        integrator -> affect!(integrator, 0.0);
        save_positions = (false, false),
    )
    margin = FunctionWrapper{Float64,Tuple{_StateVector}}(
        u -> threshold_margin(cells, layout, u),
    )
    reltol = cp.reltol
    return (
        ContinuousCallback(
            (u, t, integrator) -> margin(u),
            nothing;
            affect_neg! = integrator -> affect!(integrator, reltol),
            rootfind = SciMLBase.RightRootFind,
            save_positions = (false, false),
        ),
        safety_net,
    )
end

# The bound correction of a definition whose layers' equidistribution times
# are set during the solve ([`ActivationTime`](@ref)); `nothing` otherwise.
function _layer_correction(def::ResidualDefinition)
    closure = def.closure
    closure isa BalanceRowClosure || return nothing
    corr = closure.correction
    return estimates_layer_times(corr) ? corr : nothing
end

# The layer times' event, on every moving mesh: at the first root of the
# smallest margin of the layers still waiting for an estimate of their
# equidistribution time (to `r_hi` before the first, to `r_lo` before the
# second), each such layer that has crossed takes its estimate
# ([`estimate_layer_times!`](@ref), the margin widened by the relative
# tolerance as the deactivation's threshold is). Without such a layer the
# margin is infinite and the event never fires; the callback's types are the
# same either way, so the integrator's type does not depend on the correction.
# The state is not modified, and each estimate enters through a switch that is
# zero with zero slope where it is taken (the activation at `r_hi`, the second
# switch at `r_lo`), so the right-hand side does not jump and the node
# velocities stay consistent; the integrator re-evaluates its derivative there
# and the policy's flag rule applies as for an observer.
function _layer_time_callback(cp::PreparedProblem, check::DomainCheck, policy)
    layout = cp.def.layout
    is_moving(layout) || return ()
    corr = _layer_correction(cp.def)
    margin, estimate = if corr === nothing
        (
            FunctionWrapper{Float64,Tuple{_StateVector}}(u -> Inf),
            FunctionWrapper{Nothing,Tuple{_StateVector,Float64}}((u, t) -> nothing),
        )
    else
        reference = cp.def.setup.reference
        reltol = cp.reltol
        (
            FunctionWrapper{Float64,Tuple{_StateVector}}(
                u -> layer_time_margin(corr, layout, reference, u),
            ),
            FunctionWrapper{Nothing,Tuple{_StateVector,Float64}}(
                (u, t) -> begin
                    estimate_layer_times!(corr, layout, reference, u, t; slack = reltol)
                    forget!(check)
                    return nothing
                end,
            ),
        )
    end
    return (
        ContinuousCallback(
            (u, t, integrator) -> margin(u),
            nothing;
            affect_neg! = integrator -> begin
                estimate(integrator.u, integrator.t)
                apply_observer_flag!(integrator, policy)
                return nothing
            end,
            rootfind = SciMLBase.RightRootFind,
            save_positions = (false, false),
        ),
    )
end

# The derived state at `u`, from one residual evaluation into the check's buffer;
# `nothing`, recorded, where that evaluation raises a transport failure.
function _derived(check::DomainCheck, u, t)
    try
        evaluate!(check, u, t)
    catch failure
        failure isa TransportFailure || rethrow()
        forget!(check)
        _transport_failed!(check.monitor, failure, t)
        return nothing
    end
    return check.ws.derived
end
