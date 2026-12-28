# One run of the Douglas fir section of examples/douglas_fir_deck.jl, 5 cm wide
# and 12 mm deep, both sides open to the ambient air, the grain along the
# section, on a fixed mesh or on one that moves with the solid.
#
# Run from the root of the checkout being measured, pinned, one thread:
#   OPENBLAS_NUM_THREADS=1 taskset -c 1 julia --project=test --startup-file=no \
#       --threads=1 scripts/timing/douglas_fir_section_run.jl \
#       NX NY T_END PRESSURE_TOLERANCE [POLICY [SCALE]] [--save DIR]
#       [--moving [--output-every S] [--unit-costs]]
#
#   NX NY               the cells across the width and through the depth
#   T_END               the end of the exposure [s]
#   PRESSURE_TOLERANCE  the pressure budget of `setup` [Pa]
#   POLICY              rodas5p (the default, `default_policy()`), kencarp4
#                       (`kencarp4_policy()`) or fbdf (`fbdf_policy()`), each
#                       built without a linear solver: the mesh's own
#   SCALE               the factor on both of the deck's tolerances, `abstol =
#                       SCALE · 1e-9` and `reltol = SCALE · 1e-7` (default 1: the
#                       deck's own call)
#   --save DIR          also write the run to DIR (below)
#   --moving            the moving run; the fixed run without it
#   --output-every S    the spacing of the moving run's output times [s], 1
#                       where it is not given; the end is always one of them
#   --unit-costs        measure the moving run's unit costs after its solve
#
# THE FIXED RUN times one solve in its parts: `douglas_fir_section(nx, ny; grain =
# true, t_end)` with its own output times, one a second, solved as
# `solve(problem; DOUGLAS_FIR_SOLVE..., use_ale = false, pressure_tolerance)`
# solves it: the temperature form, no callback, no recorder, the policy's own
# method and the mesh's own linear solver. `solve` is `validate_problem`,
# `setup` and `integrate`; this script makes the same three calls with the same
# keywords, so that the parts are timed apart without a second `setup`, and the
# solve is the stepping of the prepared problem alone.
#
# It prints, each figure on a line of its own as `label: value [unit]`: the whole
# wall time (setup, compilation and stepping in one) and its parts, `setup`
# with `validate_problem` (its compilation included), the first `residual!` and
# the first `jacobian!` on the initial state (each with its compilation) and the
# solve; `setup` again, compiled; the return code, the outcome, the end time
# reached, the solution's statistics, the integrator's residual evaluations and
# factorizations, and the linear solver's union of entries and its growths; the
# Jacobian's colors and passes; the linear solver's type, the BLAS and Julia
# thread counts and the CPUs the process may run on; the resident peak
# (`VmHWM` after the solve, in kB and in bytes); the bytes one `residual!` and
# one `jacobian!` allocate at the solve's last state after a first call there;
# and each boundary tag's gas outflow (the outward mass flux of the gas species
# of `get_boundary_exchange` times the tag's area, integrated over the output
# times by the trapezoid rule, per metre of depth) with the sides' share of it,
# over the first 60 s (the whole run where it ends earlier) and over the whole
# run.
#
# THE MOVING RUN solves `douglas_fir_section(nx, ny; grain = true, fixed = false,
# t_end, output_times)` as `solve(problem; DOUGLAS_FIR_SOLVE..., use_ale = true,
# pressure_tolerance)` solves it, by the same three calls: the mesh's bottom held
# and its columns through its depth, its default closure (the column closure) and
# its own linear solver (`SplitUMFPACK`). Two readers go with the solve and change
# no bit of it. A recorder around the linear solver reads the right-hand side, the
# solution and the cache after every call and forms `W x − b` against `W` itself,
# not against the union the solver factors. An observer reads the mesh of every
# accepted step on a derived state of its own. The run makes no other evaluation
# before `VmHWM` is read, when the solve returns, so that the reading is the peak of
# `setup` and of the solve, what the two readers hold in it; and none after it
# without `--unit-costs`, to which the lines of `setup, compiled` and of the bytes one
# `residual!` and one `jacobian!` allocate belong.
#
# It prints a line `[… s] production section NXxNY moving, …, outputs every S s,
# marks …`, the keywords `setup` and `integrate` received, the fixed run's lines
# but those of the evaluations it does not make, and:
#   - the largest row tilt (the angle of a row's segment from the level it starts
#     at), the largest dropped conductance with its face, the largest alternation
#     of the rows with its face and the least corner fraction with its cell, over
#     every accepted step, each with its time; the thinnest column and the
#     columns' mean at the end, over the 12 mm;
#   - the products of the split linear solve with the union, on average and at
#     most over the solves its iteration served; each matrix it factored whole
#     with its time and the solves those factors served;
#   - the largest relative residual of a linear solve with its time, plain,
#     `‖W x − b‖/‖b‖`, and in the solver's units, `‖ρ (W x − b)‖/‖ρ b‖` with
#     `ρᵢ = 1/(|Wᵢᵢ| τᵢ)` and `τ` the tolerances of the solve's rows;
#   - at the first accepted step at or past each mark, 1, 10, 30, 60, 120, 300 and
#     600 s where they lie within the run and its end, a line `[… s] MARK key=value
#     …`: the mark, the time reached and the step; the wall time since the solve
#     began and the part of it the two readers took; the counts so far, among them
#     the solves on a fresh `W` (`fresh_W`) with their wall time, their
#     factorization in it (`fresh_W_s`), and the others' (`further_solves_s`); the
#     union's growths, the analyses of its blocks, its entries, and the entries of
#     the factors of the physics' block and the mesh's (`factors_physics`,
#     `factors_mesh`); the resident peak and the resident set; the largest
#     residuals and the mesh's figures, at the mark, since the mark before and
#     since the start;
#   - last, a line `[… s] END key=value …` with the whole run's.
#
# With `--unit-costs` it measures, after all of these but the last line, at the
# solve's last state and on its last `W`:
#   - the bytes held at the solve's end by the Jacobian's passes and its pattern, the
#     residual's workspace, `J`, `W`, the integrator's vectors, the union and what
#     filters `W` into it, the split's blocks as UMFPACK holds them, their factors by
#     UMFPACK's own count, the split's other arrays, the snapshots and the solution's
#     series; all of them together, an array two of them share counted once; and the
#     snapshots and the series over the number of output times;
#   - the wall time of `setup`, compiled; of a `residual!` and a `jacobian!`, with the
#     bytes each allocates after a first call, and the solve's Jacobians at that time
#     over the solve's wall, whose compilation is in it; of a factorization of each
#     block on its analysis, of its analysis and factorization afresh, of a solve of
#     the split on the factors held, with its products, for the residual at the last
#     state, and of a product with the union. Each is the least and the median of five
#     calls where one takes under 1 s, of three under 10 s and otherwise of two, after
#     a call that is not counted, each after `GC.gc()`;
#   - the load average before and after them.
#
# Before its last line the moving run asserts, and prints `FAILED:` with what it
# read where one does not hold:
#   1. the largest plain relative residual of a linear solve is below 1e-8;
#   2. every residual is finite;
#   3. the recorder holds as many solves as the solution's statistics count;
#   4. between every two marks, from the start to the end, the largest plain
#      relative residual is above zero where a step was attempted.
# The exit code is 0 where all four hold (`checks=PASS` in the last line) and the
# solve ended `Success` at T_END, 3 where one of the four does not, and otherwise 4.
#
# With --save, writes DIR/LABEL.jls (`Serialization`), everything in it read
# from the solution after the solve: a NamedTuple of the run's `label`, mesh
# `nx` and `ny`, `policy`, `scale`, `tend`, pressure budget `ptol`, `abstol`
# and `reltol`, the absolute-tolerance vector of its rows `abstol_rows`, its
# `retcode`, `outcome`, `stats` (the solution's statistics) and `counts` (the
# integrator's: `naccept`, `nreject`, `nf`, `njacs`, `nw`, `nsolve`, `nnewton`,
# `nnlfail`, the union's `growths` and the end time `t_end`), the output times
# `t`, the mass loss rate `mlr`, the back and surface temperatures `back_T` and
# `surface_T`, the largest pore pressure `pmax`, the gas `species` and their
# `gas_inv` inventories, the largest surface residual of each boundary tag
# `boundary_residual`, the largest K-orthogonality defect `orthogonality`, the
# snapshots at every output time `snap_t` and `snap_u`, the last state `u_end`,
# and the whole wall time `wall`; of the moving run also the solution's `columns`
# and the runner's own records, `solves` of every linear solve and `steps` of
# every accepted step.

using Pyrolysis
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian: jacobian!, jac_prototype
using Pyrolysis.Integration:
    DiscreteCallback,
    SciMLBase,
    SplitState,
    _analyse!,
    _refactor!,
    _reference_rows,
    _structured_cache,
    default_linear_solver,
    least_corner_fraction
using Pyrolysis.Kernels:
    GasTransportKernel,
    ThermalBoundaryKernel,
    dropped_conductance,
    exchanging_faces,
    find_kernel
using Pyrolysis.Meshes: row_alternation
using Pyrolysis.States: DerivedState, derive!
using LinearAlgebra: BLAS, diag, issuccess, mul!, norm
import LinearSolve
using Printf
using Serialization
using SparseArrays: LibSuiteSparse, SparseMatrixCSC, UMFPACK, nnz
using Statistics: median

include(joinpath(@__DIR__, "..", "..", "examples", "douglas_fir_deck.jl"))

const USAGE =
    "usage: douglas_fir_section_run.jl NX NY T_END PRESSURE_TOLERANCE [POLICY [SCALE]] " *
    "[--save DIR] [--moving [--output-every S] [--unit-costs]]"
const POLICIES = (rodas5p = default_policy, kencarp4 = kencarp4_policy, fbdf = fbdf_policy)
# The tags whose outflow is the sides'
const SIDES = (:left, :right)
# The window of the first share [s]
const FIRST_WINDOW = 60.0
# The marks of the moving run [s], beside its end
const MARKS = (1.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0)
# What the largest plain relative residual of a linear solve stays below
const RESIDUAL_BOUND = 1e-8
# The moving run's exit codes: an assertion that does not hold, and a solve that
# did not end `Success` at its end time
const EXIT_UNMET = 3
const EXIT_UNFINISHED = 4

say(label, value, unit = "") =
    (println(label, ": ", value, isempty(unit) ? "" : " " * unit); flush(stdout))
seconds(label, t) = say(label, @sprintf("%.3f", t), "s")

function status_field(key)
    for line in eachline("/proc/self/status")
        startswith(line, key * ":") && return strip(line[(length(key)+2):end])
    end
    return "unknown"
end
status_kB(key) = parse(Int, first(split(status_field(key))))
load_average() = first(split(read("/proc/loadavg", String)))

function arguments(args)
    save, spacing, moving, unit_costs = nothing, nothing, false, false
    rest = String[]
    k = 1
    while k <= length(args)
        if args[k] == "--moving"
            moving = true
            k += 1
        elseif args[k] == "--unit-costs"
            unit_costs = true
            k += 1
        elseif args[k] in ("--save", "--output-every")
            k < length(args) || error(USAGE)
            if args[k] == "--save"
                save = abspath(args[k+1])
            else
                spacing = parse(Float64, args[k+1])
            end
            k += 2
        else
            push!(rest, args[k])
            k += 1
        end
    end
    4 <= length(rest) <= 6 || error(USAGE)
    policy = length(rest) >= 5 ? Symbol(rest[5]) : :rodas5p
    haskey(POLICIES, policy) ||
        error("the policy is one of $(join(keys(POLICIES), ", ")), not $policy")
    moving || spacing === nothing || error("--output-every is the moving run's: $USAGE")
    moving || !unit_costs || error("--unit-costs is the moving run's: $USAGE")
    spacing === nothing || spacing > 0 || error("the output times are S > 0 seconds apart")
    return (;
        nx = parse(Int, rest[1]),
        ny = parse(Int, rest[2]),
        t_end = parse(Float64, rest[3]),
        ptol = parse(Float64, rest[4]),
        policy,
        scale = length(rest) >= 6 ? parse(Float64, rest[6]) : 1.0,
        save,
        moving,
        spacing = something(spacing, 1.0),
        unit_costs,
    )
end

# The deck's solve keywords, split as `solve` hands them to `setup` and to
# `integrate`, which takes the policy beside them; a keyword the deck adds is
# refused rather than left out.
function keywords(a)
    Set(keys(DOUGLAS_FIR_SOLVE)) ==
    Set((:abstol, :reltol, :dtmin, :radiation_model, :min_thickness)) ||
        error("DOUGLAS_FIR_SOLVE holds $(keys(DOUGLAS_FIR_SOLVE)): hand every one on")
    s = DOUGLAS_FIR_SOLVE
    prepared = (;
        abstol = a.scale * s.abstol,
        reltol = a.scale * s.reltol,
        radiation_model = s.radiation_model,
        use_ale = a.moving,
        pressure_tolerance = a.ptol,
    )
    stepping = (; dtmin = s.dtmin, min_thickness = s.min_thickness)
    return prepared, stepping
end

# ---------------------------------------------------------------- what both runs print

# The run's name, its arguments and the machine's load, before the solve.
function announce(a, prepared)
    label = @sprintf(
        "douglas_fir_section%s_%dx%d_%s_scale%g_%gs_%gPa",
        a.moving ? "_moving" : "",
        a.nx,
        a.ny,
        a.policy,
        a.scale,
        a.t_end,
        a.ptol
    )
    say("run", label)
    say("cells", "$(a.nx) x $(a.ny)")
    say("end time", a.t_end, "s")
    say("pressure tolerance", a.ptol, "Pa")
    say("policy", a.policy)
    say("tolerance scale", a.scale)
    say("abstol", prepared.abstol)
    say("reltol", prepared.reltol)
    say("load average before", load_average())
    return label
end

# How the solve ended, its counts, the linear solver's and the process's; returns
# the integrator's counts, the union's growths among them.
function say_solution(sol, cp, peak_kB)
    raw = sol.raw_solution
    say("return code", sol.retcode)
    say("outcome", sol.outcome)
    say("end time reached", raw.t[end], "s")
    for f in fieldnames(SolverStatistics)
        say(replace(string(f), '_' => ' '), getfield(sol.statistics, f))
    end
    s = raw.stats
    say("integrator residual evaluations", s.nf)
    say("factorizations", s.nw)
    cache = hasproperty(raw, :interp) ? _structured_cache(raw.interp.cache) : nothing
    growths = cache === nothing ? -1 : cache.growths
    say("union growths", cache === nothing ? "none (no union filter)" : growths)
    say("union entries", cache === nothing ? "none (no union filter)" : nnz(cache.union))
    say("colors", cp.jacobian.n_colors)
    say("color passes", length(cp.jacobian.passes))
    say("linear solver", nameof(typeof(mesh_solver(raw.alg.linsolve))))
    say("BLAS threads", BLAS.get_num_threads())
    say("Julia threads", Threads.nthreads())
    say("allowed CPUs", status_field("Cpus_allowed_list"))
    say("resident peak", peak_kB, "kB")
    say("resident peak in bytes", 1024 * peak_kB, "B")
    return (;
        naccept = s.naccept,
        nreject = s.nreject,
        nf = s.nf,
        njacs = s.njacs,
        nw = s.nw,
        nsolve = s.nsolve,
        nnewton = s.nnonliniter,
        nnlfail = s.nnonlinconvfail,
        growths,
        t_end = raw.t[end],
    )
end

# The bytes one residual into `du` and one colored Jacobian into `J` allocate at `u`,
# each after a first call there.
function say_allocations(cp, u, t, du = similar(u), J = jac_prototype(cp.jacobian))
    residual!(du, u, cp.def, t, cp.ws)
    jacobian!(J, cp.jacobian, u, t)
    r = @allocated residual!(du, u, cp.def, t, cp.ws)
    j = @allocated jacobian!(J, cp.jacobian, u, t)
    say("residual! allocation at the last state", r, "B")
    say("jacobian! allocation at the last state", j, "B")
    return nothing
end

trapezoid(t, y) = sum((t[k] - t[k-1]) * (y[k] + y[k-1]) / 2 for k = 2:length(t); init = 0.0)

# Each boundary tag's gas outflow, integrated over the output times up to `upto`
# [kg per metre of depth], an unknown entry counted as none.
function outflows(sol, upto)
    k = findlast(<=(upto), sol.t)
    t = sol.t[1:k]
    out = Dict{Symbol,Float64}()
    for tag in keys(sol.gas.boundary)
        ex = get_boundary_exchange(sol, tag)
        rate = [sum(view(ex.fluxes, :, j)) * sol.boundary_area[tag][j] for j = 1:k]
        out[tag] = trapezoid(t, replace(rate, NaN => 0.0))
    end
    return out
end

function shares(sol, upto, window)
    out = outflows(sol, upto)
    total = sum(values(out))
    for tag in sort(collect(keys(out)))
        say("gas outflow, $tag, $window", @sprintf("%.6e", out[tag]), "kg/m")
    end
    side = sum(out[tag] for tag in SIDES)
    say("side share of the gas outflow, $window", @sprintf("%.2f", 100 * side / total), "%")
    return nothing
end

function say_outflows(sol)
    upto = min(FIRST_WINDOW, last(sol.t))
    window = @sprintf("first %g s", FIRST_WINDOW)
    say(
        "first window",
        upto < FIRST_WINDOW ? @sprintf("0 to %g s (the whole run: it ends first)", upto) :
        @sprintf("0 to %g s", upto),
    )
    shares(sol, upto, window)
    shares(sol, last(sol.t), "whole run")
    return nothing
end

# Writes the run to `dir`, the fields of `records` beside the solution's.
function save_run(dir, a, label, cp, sol, counts, wall, records = (;))
    store = sol.snapshots
    data = (;
        label,
        nx = a.nx,
        ny = a.ny,
        route = :plain,
        policy = a.policy,
        scale = a.scale,
        tend = a.t_end,
        ptol = a.ptol,
        abstol = a.scale * DOUGLAS_FIR_SOLVE.abstol,
        reltol = a.scale * DOUGLAS_FIR_SOLVE.reltol,
        abstol_rows = copy(cp.abstol),
        energy_form = :temperature,
        retcode = sol.retcode,
        outcome = sol.outcome,
        stats = NamedTuple{fieldnames(SolverStatistics)}(
            Tuple(getfield(sol.statistics, f) for f in fieldnames(SolverStatistics)),
        ),
        counts,
        t = copy(sol.t),
        mlr = copy(sol.mass_loss_rate),
        back_T = copy(sol.extras.back_temperature),
        surface_T = copy(sol.surface_T),
        pmax = copy(sol.gas.pressure_max),
        species = copy(sol.gas.species),
        gas_inv = copy(sol.gas.inventories),
        boundary_residual = Dict(
            tag => maximum(b.residual) for (tag, b) in sol.gas.boundary
        ),
        orthogonality = isempty(sol.gas.orthogonality) ? NaN :
                        maximum(sol.gas.orthogonality),
        snap_t = copy(snapshot_times(store)),
        snap_u = [copy(u) for u in store.states],
        u_end = copy(sol.raw_solution.u[end]),
        wall,
        audit = nothing,
        species_audit = nothing,
        records...,
    )
    mkpath(dir)
    path = joinpath(dir, label * ".jls")
    serialize(path, data)
    say("saved", path)
    return nothing
end

# ---------------------------------------------------------------- the fixed run

function fixed_run(a)
    prepared, stepping = keywords(a)
    label = announce(a, prepared)
    problem = douglas_fir_section(a.nx, a.ny; grain = true, t_end = a.t_end)
    t0 = first(problem.tspan)

    local cp, sol, t_setup, t_residual, t_jacobian, t_solve
    started = time()
    whole = @elapsed begin
        t_setup = @elapsed begin
            validate_problem(problem)
            cp = setup(problem; prepared...)
        end
        u = copy(cp.u0)
        du = similar(u)
        J = jac_prototype(cp.jacobian)
        t_residual = @elapsed residual!(du, u, cp.def, t0, cp.ws)
        t_jacobian = @elapsed jacobian!(J, cp.jacobian, u, t0)
        integrator_policy = POLICIES[a.policy]()
        t_solve = @elapsed sol = integrate(cp; stepping..., integrator_policy, started)
    end
    peak_kB = status_kB("VmHWM")
    t_warm = @elapsed setup(problem; prepared...)
    seconds("whole", whole)
    seconds("setup", t_setup)
    seconds("first residual!", t_residual)
    seconds("first jacobian!", t_jacobian)
    seconds("solve", t_solve)
    seconds("setup, compiled", t_warm)
    say("load average after", load_average())
    counts = say_solution(sol, cp, peak_kB)
    raw = sol.raw_solution
    say_allocations(cp, copy(raw.u[end]), raw.t[end])
    say_outflows(sol)
    a.save === nothing || save_run(a.save, a, label, cp, sol, counts, whole)
    return 0
end

# ---------------------------------------------------------------- the moving run

# One linear solve: the time of the last accepted step before it [s]; whether it was
# the first on its `W` and whether it analysed the union's blocks; its products with
# the union; whether it factored the whole union, and whether the whole union's
# factors gave its solution; its relative residuals against `W`, plain and in the
# solver's units; and its wall time [s].
const LinearSolveRecord = @NamedTuple{
    t::Float64,
    fresh::Bool,
    analysed::Bool,
    products::Int,
    factored_whole::Bool,
    whole::Bool,
    plain::Float64,
    own::Float64,
    wall::Float64,
}

# One accepted step: its end and its length [s], the largest row tilt [rad], the
# largest dropped conductance and its face, the least corner fraction and its cell,
# and the rows' alternation and its face.
const StepRecord = @NamedTuple{
    t::Float64,
    dt::Float64,
    tilt::Float64,
    dropped::Float64,
    dropped_face::Int,
    corner::Float64,
    corner_cell::Int,
    alternation::Float64,
    alternation_face::Int,
}

# One point of the run its intervals lie between, the start, a mark or the end: its
# name, the linear solves and the accepted steps recorded up to it, and the steps
# attempted.
const MarkRecord = @NamedTuple{name::String, solves::Int, steps::Int, attempts::Int}

# What the recorder and the observer write down: the time of the last accepted step
# [s], every linear solve, every accepted step and every mark passed, the first being
# the start; the epochs the run and its solve began at; and the wall time the two
# readers took [s].
mutable struct RunRecord
    t::Float64
    const solves::Vector{LinearSolveRecord}
    const steps::Vector{StepRecord}
    const marks::Vector{MarkRecord}
    const run_began::Float64
    solve_began::Float64
    readers::Float64
end
RunRecord() = RunRecord(
    0.0,
    LinearSolveRecord[],
    StepRecord[],
    MarkRecord[(; name = "the start", solves = 0, steps = 0, attempts = 0)],
    time(),
    NaN,
    0.0,
)

# A line of the moving run stamped with the wall time since it began.
function stamped(record::RunRecord, words...)
    println(@sprintf("[%7.1f s] ", time() - record.run_began), words...)
    flush(stdout)
    return nothing
end
pairs_line(r) = join(("$k=$v" for (k, v) in pairs(r)), " ")
e3(x) = @sprintf("%.3e", x)

# The relative residuals of `x` as a solution of `W x = b`: `plain` in the 2-norm, and
# `own` in the units of the split linear solve, each row over the size of its diagonal
# entry times its tolerance in `τ` (over the tolerance alone where that entry is zero;
# tolerances of one while `τ` is empty). Against a `b` of zeros, the residual itself.
function relative_residuals(W, x, b, τ)
    r = W * x - b
    d = diag(W)
    ρ = map(eachindex(b)) do i
        σ = isempty(τ) ? 1.0 : τ[i]
        iszero(d[i]) ? 1 / σ : 1 / (abs(d[i]) * σ)
    end
    over(residual, whole) = iszero(whole) ? residual : residual / whole
    return (; plain = over(norm(r), norm(b)), own = over(norm(ρ .* r), norm(ρ .* b)))
end

# The split linear solve `inner` with every solve written to `record`: the residuals
# are the returned solution's, against the matrix the integrator handed the solve.
struct RecordedSolve{A} <: LinearSolve.AbstractSparseFactorization
    inner::A
    record::RunRecord
end
mesh_solver(alg) = alg
mesh_solver(alg::RecordedSolve) = alg.inner

LinearSolve.init_cacheval(
    alg::RecordedSolve,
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
    alg.inner,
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

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::RecordedSolve; kwargs...)
    began = time()
    record = alg.record
    c = cache.cacheval
    s = c.inner::SplitState
    fresh, analysed = cache.isfresh, s.analysed
    growths, products, wholes = c.growths, s.products, s.wholes
    wall = @elapsed solution = SciMLBase.solve!(cache, alg.inner; kwargs...)
    (; plain, own) = relative_residuals(cache.A, cache.u, cache.b, c.tolerance)
    push!(
        record.solves,
        (;
            record.t,
            fresh,
            analysed = fresh && (c.growths != growths || !analysed),
            products = s.products - products,
            factored_whole = s.wholes != wholes,
            whole = s.whole_serves,
            plain,
            own,
            wall,
        ),
    )
    record.readers += time() - began - wall
    return solution
end

# A function of the integrator that reads its accepted step: the state is mapped into a
# derived state of its own, so that nothing the solve reads is written, and the figures
# are the package's own functions of it, the rows' alternation on the row faces the
# solve's stop reads it on. A row's segment starts level, so its tilt is its angle from
# the first axis.
function step_reader(cp)
    (; layout, kernels) = cp.def
    state_setup = cp.def.setup
    topology = state_setup.topology
    ds = DerivedState{Float64}(layout, state_setup, copy(cp.ws.T_warm))
    gas = find_kernel(GasTransportKernel, kernels)
    exchanging = exchanging_faces(find_kernel(ThermalBoundaryKernel, kernels), topology)
    rows = _reference_rows(topology, state_setup.reference)
    function tilt(f)
        a, b = topology.faces[f].nodes
        return atan(abs(ds.x[2b] - ds.x[2a]), abs(ds.x[2b-1] - ds.x[2a-1]))
    end
    return integrator -> begin
        u = integrator.u
        derive!(ds, u, layout, state_setup)
        dropped = dropped_conductance(gas, ds, topology; exchanging)
        alternation = row_alternation(rows, ds.geometry.face_normal)
        corner, corner_cell = least_corner_fraction(u, layout, topology)
        return (;
            t = Float64(integrator.t),
            dt = Float64(integrator.dt),
            tilt = maximum(tilt, rows.faces),
            dropped = dropped.largest,
            dropped_face = dropped.face,
            corner,
            corner_cell,
            alternation = alternation.largest,
            alternation_face = alternation.face,
        )
    end
end

# The first row of `rows` whose `key` is largest, or least; a `NaN` counts as either.
at_largest(rows, key) = rows[argmax([row[key] for row in rows])]
at_least(rows, key) = rows[argmin([row[key] for row in rows])]
# The largest `key` of `rows` and its time, both `NaN` where there is no row
function largest(rows, key)
    isempty(rows) && return NaN, NaN
    row = at_largest(rows, key)
    return row[key], row.t
end

# What was recorded since the last mark passed.
since_mark(record::RunRecord) = (
    view(record.solves, (last(record.marks).solves+1):length(record.solves)),
    view(record.steps, (last(record.marks).steps+1):length(record.steps)),
)

# The entries of the factors `L` and `U` of `F`, none where it holds none.
factor_entries(F) = issuccess(F) ? sum(UMFPACK.umf_lunz(F)[1:2]) : 0

# The rows' largest alternation since the last mark and since the start, with the times.
function alternation_keys(record)
    _, recent = since_mark(record)
    mark, mark_t = largest(recent, :alternation)
    start, start_t = largest(record.steps, :alternation)
    return (;
        alternation_max_since_mark = e3(mark),
        alternation_max_since_mark_at_s = @sprintf("%.6g", mark_t),
        alternation_max_since_start = e3(start),
        alternation_max_since_start_at_s = @sprintf("%.6g", start_t),
    )
end

# The figures of the line at the mark `mark` [s], read at the integrator's accepted step.
function mark_figures(record, mark, integrator)
    solves, steps = record.solves, record.steps
    recent_solves, recent = since_mark(record)
    step = last(steps)
    s = integrator.stats
    c = _structured_cache(integrator.cache)
    wall(fresh) = sum(r.wall for r in solves if r.fresh == fresh; init = 0.0)
    return (;
        mark_s = @sprintf("%g", mark),
        t_s = @sprintf("%.6g", step.t),
        dt_s = @sprintf("%.4g", step.dt),
        wall_s = @sprintf("%.1f", time() - record.solve_began),
        recorder_s = @sprintf("%.1f", record.readers),
        accepted = s.naccept,
        rejected = s.nreject,
        residuals = s.nf,
        jacobians = s.njacs,
        factorisations = s.nw,
        linear_solves = length(solves),
        fresh_W = count(r -> r.fresh, solves),
        fresh_W_s = @sprintf("%.1f", wall(true)),
        further_solves_s = @sprintf("%.1f", wall(false)),
        products = sum(r.products for r in solves; init = 0),
        ways_out = count(r -> r.factored_whole, solves),
        growths = c.growths,
        analyses = count(r -> r.analysed, solves),
        union_nnz = nnz(c.union),
        factors_physics = factor_entries(c.inner.pp),
        factors_mesh = factor_entries(c.inner.mm),
        VmHWM_kB = status_kB("VmHWM"),
        VmRSS_kB = status_kB("VmRSS"),
        load1 = load_average(),
        plain_since_mark = e3(first(largest(recent_solves, :plain))),
        plain_since_start = e3(first(largest(solves, :plain))),
        own_since_mark = e3(first(largest(recent_solves, :own))),
        own_since_start = e3(first(largest(solves, :own))),
        tilt_deg = @sprintf("%.3f", rad2deg(step.tilt)),
        tilt_max_since_mark = @sprintf("%.3f", rad2deg(first(largest(recent, :tilt)))),
        dropped_share = @sprintf("%.5f", step.dropped),
        dropped_max_since_mark = @sprintf("%.5f", first(largest(recent, :dropped))),
        corner_fraction = @sprintf("%.5f", step.corner),
        corner_min_since_mark = @sprintf(
            "%.5f",
            minimum(r -> r.corner, recent; init = Inf)
        ),
        alternation = e3(step.alternation),
        alternation_keys(record)...,
    )
end

# Closes the interval since the last mark at the point `name` of the run, `attempts`
# steps attempted up to it.
pass!(record::RunRecord, name, attempts) = push!(
    record.marks,
    (; name, solves = length(record.solves), steps = length(record.steps), attempts),
)

# The callback that writes every accepted step to `record`, and prints a line at the
# first one at or past each of `marks`, the last of which is the run's end.
function observer(cp, record::RunRecord, marks)
    read_step = step_reader(cp)
    ahead = collect(marks)
    return DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> begin
            began = time()
            step = read_step(integrator)
            push!(record.steps, step)
            record.t = step.t
            while !isempty(ahead) && step.t >= first(ahead)
                mark = popfirst!(ahead)
                stamped(
                    record,
                    "MARK ",
                    pairs_line(mark_figures(record, mark, integrator)),
                )
                name = isempty(ahead) ? "the end" : @sprintf("the mark %g s", mark)
                pass!(record, name, integrator.stats.naccept + integrator.stats.nreject)
            end
            record.readers += time() - began
            return nothing
        end;
        save_positions = (false, false),
    )
end

# The assertions of the moving run that do not hold, each named with what was read:
# `solves` holds the relative residuals `plain` and `own` of every linear solve
# recorded; `marks` the start of the run, its marks and its end, each with its `name`,
# the `solves` recorded and the steps attempted (`attempts`) up to it; `counted` is
# the solution's count of linear solves. The bound is read over the finite residuals,
# the others being the second assertion's.
function unmet(solves, marks, counted)
    out = String[]
    top = maximum((r.plain for r in solves if isfinite(r.plain)); init = 0.0)
    top < RESIDUAL_BOUND || push!(
        out,
        "the largest plain relative residual of a linear solve, $(e3(top)), is not below " *
        "$RESIDUAL_BOUND",
    )
    lost = count(r -> !(isfinite(r.plain) && isfinite(r.own)), solves)
    lost == 0 ||
        push!(out, "$lost of $(length(solves)) linear solves have no finite residual")
    length(solves) == counted || push!(
        out,
        "the recorder holds $(length(solves)) linear solves, the solution's statistics " *
        "count $counted",
    )
    for (from, to) in zip(marks, Iterators.drop(marks, 1))
        steps = to.attempts - from.attempts
        interval = view(solves, (from.solves+1):to.solves)
        steps > 0 &&
            all(r -> iszero(r.plain), interval) &&
            push!(
                out,
                "no plain relative residual above zero was recorded from $(from.name) to " *
                "$(to.name) ($(length(interval)) linear solves recorded, $steps steps " *
                "attempted)",
            )
    end
    return out
end

at(row) = @sprintf("at %.6g s", row.t)

# The mesh's figures over the accepted steps `steps`, and the columns' thickness at
# the end of `sol`.
function say_mesh(steps, sol)
    say("accepted steps read", length(steps))
    isempty(steps) && return nothing
    r = at_largest(steps, :tilt)
    say("largest row tilt", @sprintf("%.3f", rad2deg(r.tilt)), "deg " * at(r))
    r = at_largest(steps, :dropped)
    say(
        "largest dropped conductance",
        @sprintf("%.4g", r.dropped),
        at(r) * ", face $(r.dropped_face)",
    )
    r = at_largest(steps, :alternation)
    say(
        "largest alternation of the rows",
        e3(r.alternation),
        at(r) * ", face $(r.alternation_face)",
    )
    r = at_least(steps, :corner)
    say(
        "least corner fraction",
        @sprintf("%.5f", r.corner),
        at(r) * ", cell $(r.corner_cell)",
    )
    share(h) = @sprintf("%.5f", h / DOUGLAS_FIR_THICKNESS)
    depth = @sprintf("of %g mm", 1e3 * DOUGLAS_FIR_THICKNESS)
    say("thinnest column at the end", share(minimum(sol.columns.thickness[:, end])), depth)
    say("mean column at the end", share(sol.extras.thickness_history[end]), depth)
    return nothing
end

# The linear solve's figures over `solves`. A matrix factored whole serves every solve
# up to the next one on a fresh `W`.
function say_linear_solve(solves)
    products = [q.products for q in solves if !q.whole]
    say("linear solves recorded", length(solves))
    isempty(products) || say(
        "products a solve the iteration served",
        @sprintf(
            "%.3f on average, %d at most",
            sum(products) / length(products),
            maximum(products)
        ),
    )
    for k in eachindex(solves)
        solves[k].factored_whole || continue
        next = findnext(q -> q.fresh, solves, k + 1)
        served = something(next, length(solves) + 1) - k
        say("the whole union factored", at(solves[k]) * ", serving $served solves")
    end
    isempty(solves) && return nothing
    for (key, units) in ((:plain, "plain"), (:own, "in the solver's units"))
        r = at_largest(solves, key)
        say("largest relative residual of a linear solve, $units", e3(r[key]), at(r))
    end
    return nothing
end

# ---------------------------------------------------------------- the moving run's unit costs

# The least and the median wall time of `f` [s] and the number of calls they are read
# from: a first call is not counted, and the second's time sizes the repeats, each after
# a full collection.
function unit_cost(f)
    times = Float64[]
    sample() = (GC.gc(); @elapsed f())
    sample()
    push!(times, sample())
    calls = first(times) < 1 ? 5 : first(times) < 10 ? 3 : 2
    while length(times) < calls
        push!(times, sample())
    end
    return (; least = minimum(times), middle = median(times), calls)
end
say_cost(label, c) = say(
    label,
    @sprintf("%.4e s at least, %.4e s the median of %d", c.least, c.middle, c.calls),
)

# The cache that holds the integrator's `J`, `W` and linear solve: its own or its
# nonlinear solver's.
solver_cache(cache) = hasproperty(cache, :nlsolver) ? cache.nlsolver.cache : cache

# The bytes of the factors `F` holds by UMFPACK's own count, none where it holds none.
factor_bytes(F) =
    issuccess(F) ?
    Int(
        F.info[LibSuiteSparse.UMFPACK_NUMERIC_SIZE+1] *
        F.info[LibSuiteSparse.UMFPACK_SIZE_OF_UNIT+1],
    ) : 0

# The fields of a solution of a mesh of two dimensions that hold its series
const SERIES = (
    :t,
    :cell_centers,
    :columns,
    :boundary_T,
    :surface_T,
    :mass_loss_rate,
    :boundary_mass_flux,
    :boundary_blowing_ratio,
    :boundary_area,
    :boundary_heat_flux,
    :boundary_outflow,
    :boundary_position,
    :extras,
    :gas,
    :probes,
)

# The bytes held at the end of the solve. UMFPACK's memory is outside Julia's and comes
# from its own count. A filter that reads the structure of `W` holds no copy of it: `W`
# is counted on its own line alone.
function say_bytes(cp, sol)
    cache = solver_cache(sol.raw_solution.interp.cache)
    c = cache.linsolve.cacheval
    s = c.inner
    rest(x, names) = [getfield(x, f) for f in fieldnames(typeof(x)) if !(f in names)]
    vectors =
        filter(v -> v isa Union{Vector{Float64},Vector{Vector{Float64}}}, rest(cache, ()))
    held = (
        "the Jacobian's passes" => cp.jacobian.passes,
        "the Jacobian's pattern" => cp.jacobian.pattern,
        "the residual's workspace" => cp.ws,
        "J" => cache.J,
        "W" => (cache.W, cache.linsolve.A),
        "the integrator's vectors" => vectors,
        "the filter of W" => filter(x -> x !== cache.W, rest(c, (:union, :inner))),
        "the union" => c.union,
        "the physics' block" => s.pp,
        "the mesh's block" => s.mm,
        "the split's other arrays" => rest(s, (:pp, :mm)),
        "the snapshots" => sol.snapshots,
        "the solution's series" => [getfield(sol, f) for f in SERIES],
    )
    for (label, object) in held
        say("bytes held, $label", Base.summarysize(object), "B")
    end
    factors = 0
    for (label, F) in (
        ("the physics' block", s.pp),
        ("the mesh's block", s.mm),
        ("the whole union", s.whole),
    )
        factors += factor_bytes(F)
        say("bytes held, the factors of $label", factor_bytes(F), "B")
    end
    say("bytes held in all", Base.summarysize(map(last, held)) + factors, "B")
    outputs = Base.summarysize(map(last, held[(end-1):end]))
    say("bytes of the outputs a saved time", round(Int, outputs / length(sol.t)), "B")
    return nothing
end

# The unit costs of a run at the last state of its solve and on its last `W`. The
# right-hand side of the linear solve is the residual there.
function say_unit_costs(run)
    (; cp, sol) = run
    raw = sol.raw_solution
    u, t = copy(raw.u[end]), raw.t[end]
    say("load average before the unit costs", load_average())
    say_bytes(cp, sol)
    say_cost("setup, compiled", unit_cost(() -> setup(run.problem; run.prepared...)))

    du, J = similar(u), jac_prototype(cp.jacobian)
    say_allocations(cp, u, t, du, J)
    say_cost("residual!", unit_cost(() -> residual!(du, u, cp.def, t, cp.ws)))
    jacobian = unit_cost(() -> jacobian!(J, cp.jacobian, u, t))
    say_cost("jacobian!", jacobian)
    share = sol.statistics.jacobians * jacobian.middle / run.t_solve
    say("the solve's Jacobians over its wall", @sprintf("%.1f", 100 * share), "%")

    linear = solver_cache(raw.interp.cache).linsolve
    c = linear.cacheval
    s = c.inner
    for (label, F, best) in
        (("the physics' block", s.pp, true), ("the mesh's block", s.mm, false))
        say_cost("factorization, $label", unit_cost(() -> _refactor!(F)))
        say_cost("analysis and factorization, $label", unit_cost(() -> _analyse!(F, best)))
    end
    linear.b = du
    before = s.products
    split = unit_cost(() -> SciMLBase.solve!(linear, mesh_solver(linear.alg)))
    products = (s.products - before) ÷ (split.calls + 1)
    say_cost("split solve, $products products", split)
    z = similar(du)
    say_cost("product with the union", unit_cost(() -> mul!(z, c.union, du)))
    say("load average after the unit costs", load_average())
    return nothing
end

# ---------------------------------------------------------------- the moving run's halves

# The solve and the readings made as it returns: the run up to its peak.
function solve_moving(a)
    record = RunRecord()
    prepared, stepping = keywords(a)
    marks = sort!(unique!([[m for m in MARKS if m < a.t_end]; a.t_end]))
    stamped(
        record,
        "production section $(a.nx)x$(a.ny) moving, sides open, the grain along it, ",
        "$(a.ptol) Pa, to $(a.t_end) s, outputs every $(a.spacing) s, marks ",
        join((@sprintf("%g", m) for m in marks), ", "),
        " s",
    )
    label = announce(a, prepared)
    say("keywords of setup", prepared)
    say("keywords of integrate", stepping)
    problem = douglas_fir_section(
        a.nx,
        a.ny;
        grain = true,
        sides = :open,
        fixed = false,
        t_end = a.t_end,
        output_times = sort!(unique!([collect(0.0:a.spacing:a.t_end); a.t_end])),
    )

    local cp, sol, solver, t_setup, t_solve
    started = time()
    whole = @elapsed begin
        t_setup = @elapsed begin
            validate_problem(problem)
            cp = setup(problem; prepared...)
        end
        solver = default_linear_solver(cp.def.setup.topology, cp.def.layout)
        integrator_policy = POLICIES[a.policy](RecordedSolve(solver, record))
        callback = observer(cp, record, marks)
        record.solve_began = time()
        t_solve = @elapsed sol =
            integrate(cp; stepping..., integrator_policy, callback, started)
    end
    peak_kB, resident_kB = status_kB("VmHWM"), status_kB("VmRSS")
    return (;
        a,
        label,
        prepared,
        stepping,
        problem,
        solver,
        cp,
        sol,
        record,
        whole,
        t_setup,
        t_solve,
        peak_kB,
        resident_kB,
    )
end

# The figures of `run`, a solve with the readings made as it returned, its unit costs
# where they are asked for, its assertions and its last line; returns the exit code.
function report_moving(run)
    (; a, cp, sol, record) = run
    statistics, raw = sol.statistics, sol.raw_solution
    since_last = alternation_keys(record)
    pass!(record, "the end", statistics.accepted + statistics.rejected)

    seconds("whole", run.whole)
    seconds("setup", run.t_setup)
    seconds("solve", run.t_solve)
    say("load average after", load_average())
    counts = say_solution(sol, cp, run.peak_kB)
    say_mesh(record.steps, sol)
    say_linear_solve(record.solves)
    say_outflows(sol)
    a.save === nothing || save_run(
        a.save,
        a,
        run.label,
        cp,
        sol,
        counts,
        run.whole,
        (; sol.columns, record.solves, record.steps),
    )
    a.unit_costs && say_unit_costs(run)

    failures = unmet(record.solves, record.marks, statistics.linear_solves)
    finished = sol.retcode === :Success && raw.t[end] == a.t_end
    foreach(failure -> stamped(record, "FAILED: ", failure), failures)
    finished || stamped(
        record,
        "FAILED: the solve ended $(sol.retcode), outcome $(sol.outcome), at ",
        "$(raw.t[end]) s, not Success at $(a.t_end) s",
    )
    ended = (;
        sol.retcode,
        sol.outcome,
        t_s = @sprintf("%.6g", raw.t[end]),
        setup_s = @sprintf("%.1f", run.t_setup),
        solve_s = @sprintf("%.1f", run.t_solve),
        setup_and_solve_s = @sprintf("%.1f", run.t_setup + run.t_solve),
        recorder_s = @sprintf("%.1f", record.readers),
        statistics.accepted,
        statistics.rejected,
        residuals = statistics.rhs_evaluations,
        statistics.jacobians,
        factorisations = raw.stats.nw,
        statistics.linear_solves,
        products = statistics.linear_products,
        ways_out = statistics.whole_factorizations,
        plain_max = e3(first(largest(record.solves, :plain))),
        own_max = e3(first(largest(record.solves, :own))),
        saved_times = length(sol.t),
        VmHWM_at_solve_end_kB = run.peak_kB,
        VmRSS_at_solve_end_kB = run.resident_kB,
        load1 = load_average(),
        since_last...,
        checks = isempty(failures) ? "PASS" : "FAIL",
    )
    stamped(record, "END ", pairs_line(ended))
    return !isempty(failures) ? EXIT_UNMET : finished ? 0 : EXIT_UNFINISHED
end

function moving_run(a)
    run = solve_moving(a)
    code = report_moving(run)
    return (; code, run...)
end

function main(args)
    a = arguments(args)
    return a.moving ? moving_run(a).code : fixed_run(a)
end

abspath(PROGRAM_FILE) == @__FILE__() && exit(main(ARGS))
