# The regression of the linear solve on meshes of two dimensions, on the Douglas
# fir section of examples/douglas_fir_deck.jl: `douglas_fir_section(nx, ny;
# grain = true, t_end)` solved as `solve(problem; DOUGLAS_FIR_SOLVE...,
# use_ale = false, pressure_tolerance)` solves it under the default policy
# (`validate_problem`, `setup` and `integrate` with the same keywords, no
# callback), 40 × 20 cells over 600 s at 10 Pa by default. After the solve it
# reads the integrator's linear solve from the solution
# (`sol.raw_solution.interp.cache`) and holds its counts against the ones
# recorded below, measured on this configuration: the linear solver's type, the
# accepted and rejected steps, the union's growths and its entries after its
# last growth. It measures the unit costs of the solve at its last state, a
# residual, a Jacobian, a factorization (the union's load and the numerical
# factorization, through the solve's own LinearSolve cache, less a back-solve),
# a back-solve, and a growth's analysis and factorization afresh, each the
# median of five, each after `GC.gc()`, and sets the solve's wall time beside
# the sum of the integrator's counts times these costs.
#
# Run from the root of the checkout being measured, pinned, one thread:
#   OPENBLAS_NUM_THREADS=1 taskset -c 1 julia --project=test --startup-file=no \
#       --threads=1 scripts/timing/factorization_regression.jl \
#       [NX NY T_END PRESSURE_TOLERANCE]
#
# Prints, each figure on a line of its own as `label: value [unit]`, beside its
# recorded value where one is recorded (the counts at 40 × 20, 600 s and 10 Pa;
# the fill and the times are not recorded here): the solver's type; the return
# code and the end time reached; the accepted and rejected steps; the union's
# growths and its entries; the fill of the factor held at the end (the entries
# of L and U); the relative residual ‖W x − b‖/‖b‖ of a solve with that factor,
# W the matrix the cache last factored and b the residual at the solve's last
# state, a vector to the rows' own scales (one of all ones is not, and its
# relative residual measures the conditioning of W more than the solve); the
# unit costs; the solve's wall and the sum of its counts times the unit costs,
# its parts, and the rest of the stepping per attempt in residuals; the BLAS and
# Julia thread counts, the CPUs the process may run on and the resident peak.
# Its last line is `factorization regression: PASS`, or `FAIL (…)` naming each
# count that differs from its recorded value, a solver of another type and a
# relative residual above 1e-12, with exit code 1.
#
# Given a run the runner saved (douglas_fir_section_run.jl --save DIR):
#   ... scripts/timing/factorization_regression.jl --from PATH [--dt S]
# PATH the run's file or a directory holding it alone. No solve is run: at the
# run's own states at 1, 10, 30 and 60 s and at its end (the snapshots it
# holds), the same unit costs, through one cache of `StructuredUMFPACK()` and
# one of `StructuredKLU()`, each fed the states' W = J − M/(γ Δt) in time order
# as a solve feeds it and bound to the run's tolerances (γ Rodas5P's; Δt the
# run's mean accepted step, its end time over its accepted steps, or S [s]); at
# each state and under each solver, the union's entries, its growths so far,
# the fill, the first solve (the growth included), the refactorization and the
# back-solve (medians of five, three from 20 000 cells, each after `GC.gc()`)
# and the relative residual of the solve with b the residual there. A first
# W goes through a cache of each solver before, so that no figure holds a
# compilation.

using Pyrolysis
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian: jacobian!, jac_prototype
using Pyrolysis.States: is_differential
using Pyrolysis.Integration: StructuredCache, UMFPACKState, _structured_cache
using Pyrolysis.Integration: _factor_union!
using LinearAlgebra: BLAS, norm
using LinearSolve: LinearSolve
using Printf
using Serialization
using SparseArrays: SparseArrays, nnz, nonzeros, nzrange, rowvals
using Statistics: median

const UMFPACK = SparseArrays.UMFPACK

include(joinpath(@__DIR__, "..", "..", "examples", "douglas_fir_deck.jl"))

const USAGE = "usage: factorization_regression.jl [NX NY T_END PRESSURE_TOLERANCE] | --from PATH [--dt S]"

# The configuration the counts are recorded at, and the counts: the default
# policy (Rodas5P) with `StructuredUMFPACK`, each grown union ordered by AMD
# under UMFPACK's symmetric strategy.
const RECORDED_AT = (nx = 40, ny = 20, t_end = 600.0, ptol = 10.0)
const RECORDED = (
    solver = :StructuredUMFPACK,
    accepted = 1377,
    rejected = 50,
    growths = 194,
    union = 486_400,
)
const RELATIVE_RESIDUAL_BOUND = 1e-12
const REPEATS = 5
const REPEATS_LARGE = 3
const LARGE = 20_000
const MARKS = (1.0, 10.0, 30.0, 60.0)
# Rodas5P's γ: its W is J − M/(γ Δt)
const RODAS5P_GAMMA = 0.21193756319429014

say(label, value, unit = "") =
    (println(label, ": ", value, isempty(unit) ? "" : " " * unit); flush(stdout))
seconds(label, t) = say(label, @sprintf("%.4e", t), "s")

function status_field(key)
    for line in eachline("/proc/self/status")
        startswith(line, key * ":") && return strip(line[(length(key)+2):end])
    end
    return "unknown"
end

function arguments(args)
    from, dt = nothing, nothing
    rest = String[]
    k = 1
    while k <= length(args)
        if args[k] in ("--from", "--dt")
            k < length(args) || error(USAGE)
            args[k] == "--from" ? (from = abspath(args[k+1])) :
            (dt = parse(Float64, args[k+1]))
            k += 2
        else
            push!(rest, args[k])
            k += 1
        end
    end
    from === nothing && dt !== nothing && error(USAGE)
    from === nothing || isempty(rest) || error(USAGE)
    length(rest) in (0, 4) || error(USAGE)
    isempty(rest) && return (; RECORDED_AT..., from, dt)
    return (;
        nx = parse(Int, rest[1]),
        ny = parse(Int, rest[2]),
        t_end = parse(Float64, rest[3]),
        ptol = parse(Float64, rest[4]),
        from,
        dt,
    )
end

# `setup`'s keywords as `solve` hands them for the deck at a tolerance scale
prepared_keywords(ptol, scale) = (;
    abstol = scale * DOUGLAS_FIR_SOLVE.abstol,
    reltol = scale * DOUGLAS_FIR_SOLVE.reltol,
    radiation_model = DOUGLAS_FIR_SOLVE.radiation_model,
    use_ale = false,
    pressure_tolerance = ptol,
)

# The integrator's LinearSolve cache, its own or its nonlinear solver's.
function linear_cache(cache)
    hasproperty(cache, :nlsolver) && (cache = cache.nlsolver.cache)
    return hasproperty(cache, :linsolve) ? cache.linsolve : nothing
end

# The entries of the factors a structured cache holds (KLU's off-diagonal blocks
# included).
function fill_of(c::StructuredCache)
    if c.inner isa UMFPACKState
        lnz, unz = UMFPACK.umf_lunz(c.inner.factor)
        return Int(lnz + unz)
    end
    K = c.inner.cacheval
    return Int(K.lnz + K.unz + K.nzoff)
end

# The median wall time of `n` calls of `f`, each after a full collection.
function median_time(f, n)
    times = zeros(n)
    for k = 1:n
        GC.gc()
        times[k] = @elapsed f()
    end
    return median(times)
end

# A back-solve on the held factor, and the union's load with its
# refactorization and a back-solve, through the LinearSolve cache `lc`.
back_solve!(lc) = LinearSolve.solve!(lc)
function refactor_solve!(lc)
    lc.A = lc.A
    return LinearSolve.solve!(lc)
end

relative_residual(c::StructuredCache, x, b) = norm(c.union * x - b) / norm(b)

function show_count(label, value, recorded, compared, differences)
    if !compared
        say(label, "$value (not recorded)")
    else
        say(label, "$value (recorded $recorded)")
        value == recorded || push!(differences, "$label $value, recorded $recorded")
    end
    return nothing
end

function regression(a)
    compared = (a.nx, a.ny, a.t_end, a.ptol) == Tuple(RECORDED_AT)
    say("cells", "$(a.nx) x $(a.ny)")
    say("end time", a.t_end, "s")
    say("pressure tolerance", a.ptol, "Pa")
    say("policy", "rodas5p")
    problem = douglas_fir_section(a.nx, a.ny; grain = true, t_end = a.t_end)
    t0 = first(problem.tspan)
    validate_problem(problem)
    cp = setup(problem; prepared_keywords(a.ptol, 1.0)...)
    u = copy(cp.u0)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, t0, cp.ws)
    jacobian!(J, cp.jacobian, u, t0)
    local sol
    wall = @elapsed sol = integrate(
        cp;
        dtmin = DOUGLAS_FIR_SOLVE.dtmin,
        min_thickness = DOUGLAS_FIR_SOLVE.min_thickness,
        integrator_policy = default_policy(),
    )
    raw = sol.raw_solution
    s = raw.stats
    differences = String[]

    solver = nameof(typeof(raw.alg.linsolve))
    say("linear solver", "$solver (recorded $(RECORDED.solver))")
    solver === RECORDED.solver ||
        push!(differences, "linear solver $solver, recorded $(RECORDED.solver)")
    say("return code", sol.retcode)
    say("end time reached", raw.t[end], "s")
    show_count("accepted steps", s.naccept, RECORDED.accepted, compared, differences)
    show_count("rejected steps", s.nreject, RECORDED.rejected, compared, differences)
    lc = linear_cache(raw.interp.cache)
    c = _structured_cache(raw.interp.cache)
    if c === nothing
        push!(differences, "no union filter in the linear solve")
        say("factorization regression", "FAIL (" * join(differences, "; ") * ")")
        exit(1)
    end
    show_count("union growths", c.growths, RECORDED.growths, compared, differences)
    show_count("union entries", nnz(c.union), RECORDED.union, compared, differences)
    say("fill of the final factor", "$(fill_of(c)) (not recorded)")

    # A solve with the held factor, the right-hand side the residual at the last
    # state: a vector of the rows' own scales
    u_end, t_end = copy(raw.u[end]), raw.t[end]
    residual!(du, u_end, cp.def, t_end, cp.ws)
    b = copy(du)
    lc.b = b
    back_solve!(lc)
    relres = relative_residual(c, copy(lc.u), b)
    say("relative residual", @sprintf("%.3e (bound %.0e)", relres, RELATIVE_RESIDUAL_BOUND))
    relres <= RELATIVE_RESIDUAL_BOUND || push!(
        differences,
        @sprintf("relative residual %.3e above %.0e", relres, RELATIVE_RESIDUAL_BOUND),
    )

    # The unit costs at the last state
    c_residual = median_time(() -> residual!(du, u_end, cp.def, t_end, cp.ws), REPEATS)
    c_jacobian = median_time(() -> jacobian!(J, cp.jacobian, u_end, t_end), REPEATS)
    growths = c.growths
    c_back = median_time(() -> back_solve!(lc), REPEATS)
    c_both = median_time(() -> refactor_solve!(lc), REPEATS)
    c_factor = c_both - c_back
    c_growth = median_time(() -> _factor_union!(c), REPEATS)
    c.growths == growths || say("note", "the union grew while its W was refactored")
    seconds("residual!, median of $REPEATS (not recorded)", c_residual)
    seconds("jacobian!, median of $REPEATS (not recorded)", c_jacobian)
    seconds("refactorization and back-solve, median of $REPEATS (not recorded)", c_both)
    seconds("back-solve, median of $REPEATS (not recorded)", c_back)
    seconds("refactorization, the medians' difference (not recorded)", c_factor)
    seconds(
        "analysis and factorization afresh, median of $REPEATS (not recorded)",
        c_growth,
    )

    attempts = s.naccept + s.nreject
    parts = (
        residuals = s.nf * c_residual,
        jacobians = s.njacs * c_jacobian,
        factorizations = s.nw * c_factor,
        back_solves = s.nsolve * c_back,
        growths = growths * max(c_growth - c_factor, 0.0),
    )
    priced = sum(values(parts))
    say("attempts", attempts)
    say("integrator residual evaluations", s.nf)
    say("Jacobians", s.njacs)
    say("factorizations", s.nw)
    say("back-solves", s.nsolve)
    for (name, value) in pairs(parts)
        seconds("counts times unit costs, $(replace(string(name), '_' => '-'))", value)
    end
    seconds("counts times unit costs", priced)
    seconds("solve wall (not recorded)", wall)
    say("solve wall over counts times unit costs", @sprintf("%.3f", wall / priced))
    say(
        "rest of the stepping per attempt",
        @sprintf("%.2f", (wall - priced) / (attempts * c_residual)),
        "residuals",
    )
    say("BLAS threads", BLAS.get_num_threads())
    say("Julia threads", Threads.nthreads())
    say("allowed CPUs", status_field("Cpus_allowed_list"))
    say("resident peak", status_field("VmHWM"))
    say(
        "factorization regression",
        isempty(differences) ? "PASS" : "FAIL (" * join(differences, "; ") * ")",
    )
    return isempty(differences)
end

# The run file at `path`: the file, or the one file a directory holds.
function run_file(path)
    isfile(path) && return path
    files = filter(f -> endswith(f, ".jls"), readdir(path; join = true))
    length(files) == 1 ||
        error("$path holds $(length(files)) run files: name the one to read")
    return only(files)
end

# W = J − M/(γ Δt) on the Jacobian's structure at `u`.
function w_of(cp, J, u, t, dt, differential)
    jacobian!(J, cp.jacobian, u, t)
    W = copy(J)
    rows, values = rowvals(W), nonzeros(W)
    shift = inv(RODAS5P_GAMMA * dt)
    for col = 1:size(W, 2), k in nzrange(W, col)
        rows[k] == col && differential[col] && (values[k] -= shift)
    end
    return W
end

function unit_costs(a)
    file = run_file(a.from)
    r = deserialize(file)
    say("run", file)
    say("cells", "$(r.nx) x $(r.ny)")
    say("policy of the run", r.policy)
    say("tolerance scale of the run", r.scale)
    say("pressure tolerance", r.ptol, "Pa")
    problem = douglas_fir_section(r.nx, r.ny; grain = true, t_end = r.tend)
    cp = setup(problem; prepared_keywords(r.ptol, r.scale)...)
    hasproperty(r, :abstol_rows) &&
        say("absolute tolerances as the run's", cp.abstol == r.abstol_rows)
    dt = something(a.dt, r.counts.t_end / r.counts.naccept)
    say("step of W", @sprintf("%.6g", dt), "s")
    cells = r.nx * r.ny
    repeats = cells >= LARGE ? REPEATS_LARGE : REPEATS
    say("repeats", repeats)
    times = unique([filter(t -> t in r.snap_t, collect(MARKS)); last(r.snap_t)])
    states = [(t, r.snap_u[findfirst(==(t), r.snap_t)]) for t in times]
    differential = is_differential(cp.def.layout)
    du = similar(cp.u0)
    J = jac_prototype(cp.jacobian)
    solvers = (StructuredUMFPACK(), StructuredKLU())

    # Every solver's path compiled on the first W
    let state = first(states)
        t, u = state
        W = w_of(cp, J, u, t, dt, differential)
        residual!(du, u, cp.def, t, cp.ws)
        for solver in solvers
            lc = LinearSolve.init(LinearSolve.LinearProblem(W, copy(du)), solver)
            lc.cacheval.tolerance = cp.abstol
            LinearSolve.solve!(lc)
            refactor_solve!(lc)
            fill_of(lc.cacheval)
        end
    end

    for (t, u) in states
        at = @sprintf("at %g s", t)
        seconds(
            "$at, residual! median",
            median_time(() -> residual!(du, u, cp.def, t, cp.ws), repeats),
        )
        seconds(
            "$at, jacobian! median",
            median_time(() -> jacobian!(J, cp.jacobian, u, t), repeats),
        )
    end
    for solver in solvers
        name = nameof(typeof(solver))
        lc = nothing
        for (t, u) in states
            at = @sprintf("at %g s under %s", t, name)
            W = w_of(cp, J, u, t, dt, differential)
            residual!(du, u, cp.def, t, cp.ws)
            b = copy(du)
            if !all(isfinite, b)
                say("$at", "the residual is not finite: left out")
                continue
            end
            if lc === nothing
                lc = LinearSolve.init(LinearSolve.LinearProblem(W, b), solver)
                lc.cacheval.tolerance = cp.abstol
            else
                lc.A = W
                lc.b = b
            end
            first_solve = @elapsed LinearSolve.solve!(lc)
            c = lc.cacheval
            relres = relative_residual(c, copy(lc.u), b)
            both = median_time(() -> refactor_solve!(lc), repeats)
            back = median_time(() -> back_solve!(lc), repeats)
            say("$at, union entries", nnz(c.union))
            say("$at, growths so far", c.growths)
            say("$at, fill", fill_of(c))
            seconds("$at, first solve", first_solve)
            seconds("$at, refactorization and back-solve median", both)
            seconds("$at, back-solve median", back)
            seconds("$at, refactorization, the medians' difference", both - back)
            say("$at, relative residual", @sprintf("%.3e", relres))
        end
    end
    say("BLAS threads", BLAS.get_num_threads())
    say("Julia threads", Threads.nthreads())
    say("allowed CPUs", status_field("Cpus_allowed_list"))
    say("resident peak", status_field("VmHWM"))
    return true
end

function main(args)
    a = arguments(args)
    passed = a.from === nothing ? regression(a) : unit_costs(a)
    passed || exit(1)
    return nothing
end

main(ARGS)
