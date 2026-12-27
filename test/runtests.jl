using Test
using Pyrolysis

# Each test file is evaluated in its own throwaway module, so files that define
# top-level structs and constants cannot clash. The module name is derived from
# the path so new files are picked up automatically.
function _include_isolated(relpath::AbstractString)
    name = Symbol(replace(relpath, r"[/\\.\-]" => "_"))
    mod = Module(name)
    Core.eval(mod, :(include(path::AbstractString) = Base.include($mod, path)))
    Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
    Base.include(mod, joinpath(@__DIR__, relpath))
    return mod
end

function _run_isolated_test_script(relpath::AbstractString)
    script = joinpath(@__DIR__, relpath)
    cmd = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) --startup-file=no --check-bounds=yes $script`
    return success(cmd)
end

# The test files under `dir` and its subdirectories, as paths relative to this
# directory, in order.
function _jl_files_recursive(dir)
    out = String[]
    for (root, dirs, files) in walkdir(joinpath(@__DIR__, dir))
        for f in sort(files)
            startswith(f, "test_") &&
                endswith(f, ".jl") &&
                push!(out, relpath(joinpath(root, f), @__DIR__))
        end
    end
    return sort(out)
end

# The directories of module suites, each run file by file in its own module.
# `verification` holds the verification cases (`domains`); `gates` holds
# measurement scripts, `quality` the package-hygiene environment, `vtk` the
# environment of the VTK writer's tests and `type_analysis` a suite that runs
# in a process of its own.
const _SUITE_DIRS = filter(sort(readdir(@__DIR__))) do d
    isdir(joinpath(@__DIR__, d)) &&
        !(d in ("verification", "gates", "quality", "type_analysis", "vtk"))
end

# `PYROLYSIS_TEST_GROUP` runs one part of the tests, so CI can run the parts
# side by side: `jacobian` (the Jacobian suites and the multi-D checks),
# `multid` (the multi-D suites and reductions to a line), `solves` (the solve
# suites of a line and of more dimensions), `moving` (the suites of meshes of
# two dimensions that move with the solid), `kernels` (the kernel suites and
# the type analysis), `burnout` (the burnout path's suites), `policies` (the
# integration policies and the structured linear solves), `outputs` (the
# output suites), `other` (every other module suite), `domains` (the
# verification cases on a line), `domains_multid` (the verification cases of
# two and three dimensions), or `all`, the default.
const _GROUP = get(ENV, "PYROLYSIS_TEST_GROUP", "all")
const _GROUPS = (
    "all",
    "jacobian",
    "multid",
    "solves",
    "moving",
    "kernels",
    "burnout",
    "policies",
    "outputs",
    "other",
    "domains",
    "domains_multid",
)
_GROUP in _GROUPS ||
    error("PYROLYSIS_TEST_GROUP must be one of $(join(_GROUPS, ", ")), not $(_GROUP)")

const _BURNOUT = (
    joinpath("closures", "test_correction.jl"),
    joinpath("closures", "test_layer_time.jl"),
    joinpath("closures", "test_mesh_motion.jl"),
    joinpath("deactivation", "test_deactivation.jl"),
    joinpath("kernels", "test_relative_flux.jl"),
)
const _SOLVES =
    (joinpath("integration", "test_solve.jl"), joinpath("multid", "test_solve.jl"))
const _MOVING = (
    joinpath("multid", "test_column_closure.jl"),
    joinpath("multid", "test_column_holds.jl"),
    joinpath("multid", "test_columns.jl"),
    joinpath("multid", "test_convected_frames.jl"),
    joinpath("multid", "test_default_closure.jl"),
    joinpath("multid", "test_held_positions.jl"),
    joinpath("multid", "test_lateral.jl"),
    joinpath("multid", "test_mesh_tolerances.jl"),
    joinpath("multid", "test_mesh_validity.jl"),
    joinpath("multid", "test_moving_gas.jl"),
    joinpath("multid", "test_moving_tiling.jl"),
    joinpath("multid", "test_open_gas_slab.jl"),
    joinpath("multid", "test_slip_walls.jl"),
    joinpath("multid", "test_split_solve.jl"),
    joinpath("outputs", "test_column_series.jl"),
)
function _group(f)
    f in _SOLVES && return "solves"
    f in _MOVING && return "moving"
    f in _BURNOUT && return "burnout"
    f == joinpath("integration", "test_policies.jl") && return "policies"
    any(d -> startswith(f, d * "/"), ("kernels", "type_analysis")) && return "kernels"
    startswith(f, "jacobian/") && return "jacobian"
    f == joinpath("multid", "test_checks.jl") && return "jacobian"
    startswith(f, "multid/") && return "multid"
    startswith(f, "outputs/") && return "outputs"
    return "other"
end
_runs(f) = _GROUP == "all" || _GROUP == _group(f)

# The verification cases form two groups, told apart by their tags: `domains`
# holds the cases on a line and `domains_multid` those of two and three
# dimensions. `runcases.jl` runs the cases `PYROLYSIS_VERIFICATION_ONLY` names,
# so a group names its own there; a list already in the variable is left as it
# is. The tags are read from the case definitions, loaded in a module of their
# own.
function _group_case_ids(group)
    mod = Module(:verification_case_tags)
    Core.eval(mod, :(include(path::AbstractString) = Base.include($mod, path)))
    Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
    Base.include(mod, joinpath(@__DIR__, "verification", "casedefs.jl"))
    cases = Core.eval(mod, :(load_verification_cases()))
    multid(case) = any(in(case.tags), (:two_dimensional, :three_dimensional))
    return [case.id for case in cases if multid(case) == (group == "domains_multid")]
end

# The module suites run both energy forms themselves, so a run in the
# enthalpy form (`PYROLYSIS_ENERGY_STATE=enthalpy`) is the verification cases'.
const _ENTHALPY_RUN = get(ENV, "PYROLYSIS_ENERGY_STATE", "temperature") == "enthalpy"

# Each file's wall time, so a CI partition can be balanced from a run's log.
function _timed(run, label)
    t = @elapsed run()
    println("test file ", label, ": ", round(t; digits = 1), " s")
    flush(stdout)
    return nothing
end

@testset "Pyrolysis.jl" begin
    if !_ENTHALPY_RUN
        for dir in _SUITE_DIRS, f in filter(_runs, _jl_files_recursive(dir))
            _timed(() -> _include_isolated(f), f)
        end
        # The type analysis of the entry points, in a fresh process.
        type_analysis = joinpath("type_analysis", "runtests.jl")
        if _runs(type_analysis)
            @testset "type analysis (isolated)" begin
                _timed(type_analysis) do
                    @test _run_isolated_test_script(type_analysis)
                end
            end
        end
    end

    # The verification cases, in one namespace (`runcases.jl` includes the
    # case definitions once).
    if _GROUP in ("all", "domains", "domains_multid")
        f = joinpath("verification", "runcases.jl")
        _timed(f) do
            if _GROUP != "all" && !haskey(ENV, "PYROLYSIS_VERIFICATION_ONLY")
                ENV["PYROLYSIS_VERIFICATION_ONLY"] = join(_group_case_ids(_GROUP), ",")
            end
            include(joinpath(@__DIR__, f))
        end
    end
end
