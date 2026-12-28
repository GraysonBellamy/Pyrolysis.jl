#!/usr/bin/env julia
# Update every environment of the repository to the newest versions its compat
# entries admit, then report the versions the manifests hold.
#
# Usage:
#   julia scripts/update_environments.jl             # update, then report
#   julia scripts/update_environments.jl --report    # report the manifests as they stand
#
# Each environment is updated by a Julia process of its own (`Pkg.update()`),
# the root first, with automatic precompilation off: compile afterwards. The
# report goes to standard output, tab-separated: one line for each package of
# each manifest (environment, package, version); then, as comment lines, every
# package whose version differs between two environments; then one last line.
# That line is `# ONE STACK` when every environment that holds the package by
# its path agrees with the root manifest on each package the root manifest
# holds, and `# STACKS DIFFER (n)` otherwise, with exit code 1.
# `docs/Manifest.toml` is not tracked by git; it is updated like the others.
using TOML

const ROOT = dirname(@__DIR__)
const ENVIRONMENTS = (
    ".",
    "test",
    "test/quality",
    "test/vtk",
    "examples",
    "benchmark",
    "benchmark/instructions",
    "scripts",
    "scripts/profile",
    "scripts/verification",
    "scripts/macfp_pmma",
    "docs",
)

function update(environment)
    project = normpath(joinpath(ROOT, environment))
    isfile(joinpath(project, "Project.toml")) || error("no Project.toml in $project")
    @info "Updating $environment"
    command = `$(Base.julia_cmd()) --project=$project --startup-file=no -e 'using Pkg; Pkg.update()'`
    run(addenv(command, "JULIA_PKG_PRECOMPILE_AUTO" => "0"))
    return nothing
end

# The manifest of an environment: its Julia version, the version of each package
# that has one (a standard library and a package held by its path have none), and
# whether it holds this package by its path.
function manifest(environment)
    data = TOML.parsefile(normpath(joinpath(ROOT, environment, "Manifest.toml")))
    versions = Dict{String,String}()
    holds_package = false
    for (name, entries) in get(data, "deps", Dict{String,Any}()), entry in entries
        haskey(entry, "version") && (versions[name] = entry["version"])
        name == "Pyrolysis" && haskey(entry, "path") && (holds_package = true)
    end
    return (; julia = get(data, "julia_version", "?"), versions, holds_package)
end

function report(io::IO)
    manifests = [environment => manifest(environment) for environment in ENVIRONMENTS]
    println(io, "environment\tpackage\tversion")
    held = Dict{String,Dict{String,Vector{String}}}()
    for (environment, m) in manifests
        println(io, environment, "\tjulia\t", m.julia)
        for name in sort!(collect(keys(m.versions)))
            version = m.versions[name]
            println(io, environment, "\t", name, "\t", version)
            push!(
                get!(get!(held, name, Dict{String,Vector{String}}()), version, String[]),
                environment,
            )
        end
    end
    for name in sort!(collect(keys(held)))
        length(held[name]) > 1 || continue
        places = join(
            (
                "$version in $(join(held[name][version], ", "))" for
                version in sort!(collect(keys(held[name])))
            ),
            "; ",
        )
        println(io, "# DIFFERS ", name, ": ", places)
    end
    root = last(first(manifests))
    apart = Set{String}()
    for (environment, m) in manifests
        m.holds_package || continue
        for (name, version) in root.versions
            get(m.versions, name, version) == version || push!(apart, name)
        end
        m.julia == root.julia || push!(apart, "julia")
    end
    println(io, isempty(apart) ? "# ONE STACK" : "# STACKS DIFFER ($(length(apart)))")
    return isempty(apart)
end

"--report" in ARGS || foreach(update, ENVIRONMENTS)
report(stdout) || exit(1)
