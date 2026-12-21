# One run of the Douglas fir section of examples/douglas_fir_deck.jl, timed in
# its parts: `douglas_fir_section(nx, ny; grain = true, t_end)` (5 cm wide and
# 12 mm deep, both sides open to the ambient air, the grain along the section,
# its own output times, one a second), solved as
# `solve(problem; DOUGLAS_FIR_SOLVE..., use_ale = false, pressure_tolerance)`
# solves it: the temperature form, no callback, no recorder, the policy's own
# method and the mesh's own linear solver. `solve` is `validate_problem`,
# `setup` and `integrate`; this script makes the same three calls with the same
# keywords, so that the parts are timed apart without a second `setup`, and the
# solve is the stepping of the prepared problem alone.
#
# Run from the root of the checkout being measured, pinned, one thread:
#   OPENBLAS_NUM_THREADS=1 taskset -c 1 julia --project=test --startup-file=no \
#       --threads=1 scripts/timing/douglas_fir_section_run.jl \
#       NX NY T_END PRESSURE_TOLERANCE [POLICY [SCALE]] [--save DIR]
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
#
# Prints, each figure on a line of its own as `label: value [unit]`: the whole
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
# and the whole wall time `wall`.

using Pyrolysis
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian: jacobian!, jac_prototype
using Pyrolysis.Integration: _structured_cache
using LinearAlgebra: BLAS
using Printf
using Serialization
using SparseArrays: nnz

include(joinpath(@__DIR__, "..", "..", "examples", "douglas_fir_deck.jl"))

const USAGE = "usage: douglas_fir_section_run.jl NX NY T_END PRESSURE_TOLERANCE [POLICY [SCALE]] [--save DIR]"
const POLICIES = (rodas5p = default_policy, kencarp4 = kencarp4_policy, fbdf = fbdf_policy)
# The tags whose outflow is the sides'
const SIDES = (:left, :right)
# The window of the first share [s]
const FIRST_WINDOW = 60.0

say(label, value, unit = "") =
    (println(label, ": ", value, isempty(unit) ? "" : " " * unit); flush(stdout))
seconds(label, t) = say(label, @sprintf("%.3f", t), "s")

function status_field(key)
    for line in eachline("/proc/self/status")
        startswith(line, key * ":") && return strip(line[(length(key)+2):end])
    end
    return "unknown"
end
load_average() = first(split(read("/proc/loadavg", String)))

function arguments(args)
    save = nothing
    rest = String[]
    k = 1
    while k <= length(args)
        if args[k] == "--save"
            k < length(args) || error(USAGE)
            save = abspath(args[k+1])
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
    return (;
        nx = parse(Int, rest[1]),
        ny = parse(Int, rest[2]),
        t_end = parse(Float64, rest[3]),
        ptol = parse(Float64, rest[4]),
        policy,
        scale = length(rest) >= 6 ? parse(Float64, rest[6]) : 1.0,
        save,
    )
end

# The deck's solve keywords, split as `solve` hands them to `setup` and to
# `integrate`; a keyword the deck adds is refused rather than left out.
function keywords(a)
    Set(keys(DOUGLAS_FIR_SOLVE)) ==
    Set((:abstol, :reltol, :dtmin, :radiation_model, :min_thickness)) ||
        error("DOUGLAS_FIR_SOLVE holds $(keys(DOUGLAS_FIR_SOLVE)): hand every one on")
    s = DOUGLAS_FIR_SOLVE
    prepared = (;
        abstol = a.scale * s.abstol,
        reltol = a.scale * s.reltol,
        radiation_model = s.radiation_model,
        use_ale = false,
        pressure_tolerance = a.ptol,
    )
    stepping = (;
        dtmin = s.dtmin,
        min_thickness = s.min_thickness,
        integrator_policy = POLICIES[a.policy](),
    )
    return prepared, stepping
end

# The bytes one residual and one colored Jacobian allocate at `u`, each after a
# first call there.
function allocations(cp, u, t)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, t, cp.ws)
    jacobian!(J, cp.jacobian, u, t)
    r = @allocated residual!(du, u, cp.def, t, cp.ws)
    j = @allocated jacobian!(J, cp.jacobian, u, t)
    return r, j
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

function save_run(dir, a, label, cp, sol, counts, wall)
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
    )
    mkpath(dir)
    path = joinpath(dir, label * ".jls")
    serialize(path, data)
    say("saved", path)
    return nothing
end

function main(args)
    a = arguments(args)
    prepared, stepping = keywords(a)
    label = @sprintf(
        "douglas_fir_section_%dx%d_%s_scale%g_%gs_%gPa",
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
        t_solve = @elapsed sol = integrate(cp; stepping..., started)
    end
    peak_kB = parse(Int, first(split(status_field("VmHWM"))))
    t_warm = @elapsed setup(problem; prepared...)
    seconds("whole", whole)
    seconds("setup", t_setup)
    seconds("first residual!", t_residual)
    seconds("first jacobian!", t_jacobian)
    seconds("solve", t_solve)
    seconds("setup, compiled", t_warm)
    say("load average after", load_average())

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
    say("linear solver", nameof(typeof(raw.alg.linsolve)))
    say("BLAS threads", BLAS.get_num_threads())
    say("Julia threads", Threads.nthreads())
    say("allowed CPUs", status_field("Cpus_allowed_list"))
    say("resident peak", peak_kB, "kB")
    say("resident peak in bytes", 1024 * peak_kB, "B")
    r, j = allocations(cp, copy(raw.u[end]), raw.t[end])
    say("residual! allocation at the last state", r, "B")
    say("jacobian! allocation at the last state", j, "B")

    upto = min(FIRST_WINDOW, last(sol.t))
    window = @sprintf("first %g s", FIRST_WINDOW)
    say(
        "first window",
        upto < FIRST_WINDOW ? @sprintf("0 to %g s (the whole run: it ends first)", upto) :
        @sprintf("0 to %g s", upto),
    )
    shares(sol, upto, window)
    shares(sol, last(sol.t), "whole run")

    if a.save !== nothing
        counts = (;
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
        save_run(a.save, a, label, cp, sol, counts, whole)
    end
    return nothing
end

main(ARGS)
