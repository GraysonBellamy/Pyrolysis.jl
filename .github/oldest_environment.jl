# The environment of the job on the oldest Julia the package supports, in the
# active project: the package developed from this checkout, and every
# registered package it and the solvers its tests load depend on, at the
# version the test manifest holds. A version this Julia does not admit is left
# to the resolver, and a standard library of this Julia to this Julia. The test
# environment itself needs a newer Julia (its JET).
using Pkg, TOML

manifest = TOML.parsefile(joinpath("test", "Manifest.toml"))["deps"]
entry(name) = only(manifest[name])
function dependencies(name)
    deps = get(entry(name), "deps", String[])
    return deps isa AbstractDict ? collect(keys(deps)) : deps
end

held = Set{String}()
todo = vcat(
    collect(keys(TOML.parsefile("Project.toml")["deps"])),
    ["LinearSolve", "OrdinaryDiffEq", "OrdinaryDiffEqSDIRK"],
)
while !isempty(todo)
    name = pop!(todo)
    (name in held || !haskey(manifest, name)) && continue
    push!(held, name)
    append!(todo, dependencies(name))
end
pins = Dict(
    name => PackageSpec(;
        name,
        uuid = Base.UUID(entry(name)["uuid"]),
        version = VersionNumber(entry(name)["version"]),
    ) for name in held if
    haskey(entry(name), "git-tree-sha1") && !isdir(joinpath(Sys.STDLIB, name))
)
while true
    try
        Pkg.add(collect(values(pins)))
        break
    catch err
        found = match(
            r"Unsatisfiable requirements detected for package (\S+) ",
            sprint(showerror, err),
        )
        (found === nothing || !haskey(pins, found[1])) && rethrow()
        println(
            found[1],
            " ",
            pins[found[1]].version,
            " is not available on Julia ",
            VERSION,
            ": left to the resolver",
        )
        delete!(pins, found[1])
    end
end
Pkg.develop(; path = pwd())
Pkg.precompile()
Pkg.status(; mode = Pkg.PKGMODE_MANIFEST)
