"""
The kernels, closures, assembly and boundary conditions see a mesh only through
its geometry and through questions of the topology that name no coordinate
system, so every coordinate system runs one residual but for one term. The
coordinate system is read where the metric is computed (`Meshes`) and where a
problem is checked and set up (`setup`). No source file under `src/Kernels`,
`src/Closures`, `src/Assembly` or `src/BoundaryConditions` names a coordinate
type, asks for the coordinate system's dimension, or reads a topology's
coordinates.

The one term is the velocity gradient of the deformation gradient's rows, which
is taken from the cell's shape functions on a meridian section and from the sum
over its faces on every other mesh. `src/Assembly/residual.jl` selects it by the
topology's type, through the alias of a meridian section's topology that `Meshes`
defines (`MeridianTopology`), and names no coordinate type itself.
"""

using Test

const _ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const _DIRS = ("src/Kernels", "src/Closures", "src/Assembly", "src/BoundaryConditions")

# The names, each as a whole word (letters, digits, `_` and `!` bound a word),
# and the field access `.coordinates`.
const _PATTERNS = (
    [
        Regex("(?<![A-Za-z0-9_!])" * w * "(?![A-Za-z0-9_!])") for w in (
            "Planar",
            "Cylindrical",
            "Spherical",
            "CoordinateSystem",
            "geometric_dimension",
        )
    ]...,
    r"\.coordinates(?![A-Za-z0-9_!])",
)

# Every match in the file at `path`, as "label:line: match".
function _coordinate_hits(path::AbstractString, label::AbstractString = path)
    hits = String[]
    for (n, line) in enumerate(eachline(path)), p in _PATTERNS
        for m in eachmatch(p, line)
            push!(hits, "$label:$n: $(m.match)")
        end
    end
    return hits
end

# The Julia files of the four directories: in a git checkout the tracked files
# and the untracked ones git does not ignore; otherwise every file under them.
function _scanned_files()
    rel = if ispath(joinpath(_ROOT, ".git")) && Sys.which("git") !== nothing
        readlines(`git -C $_ROOT ls-files --cached --others --exclude-standard -- $_DIRS`)
    else
        [
            relpath(joinpath(r, f), _ROOT) for d in _DIRS if isdir(joinpath(_ROOT, d))
            for (r, _, fs) in walkdir(joinpath(_ROOT, d)) for f in fs
        ]
    end
    return filter(f -> endswith(f, ".jl") && isfile(joinpath(_ROOT, f)), rel)
end

@testset "no coordinate system named in the kernels, closures, assembly or conditions" begin
    files = _scanned_files()
    for d in _DIRS
        @test count(f -> startswith(f, d * "/"), files) >= 1
    end
    hits = reduce(
        vcat,
        (_coordinate_hits(joinpath(_ROOT, f), f) for f in files);
        init = String[],
    )
    isempty(hits) || @info "coordinate names found" hits
    @test isempty(hits)
end

@testset "the coordinate scan finds a planted name" begin
    source = joinpath(_ROOT, "src", "Kernels", "conduction.jl")
    lines = readlines(source)
    mktempdir() do dir
        copy = joinpath(dir, "conduction.jl")
        write(copy, join(lines, "\n"), "\n")
        @test isempty(_coordinate_hits(copy))

        planted = vcat(
            lines[1:10],
            "    topo isa MeshTopology{2,Cylindrical} && return 0",
            lines[11:end],
        )
        write(copy, join(planted, "\n"), "\n")
        @test _coordinate_hits(copy, "copy") == ["copy:11: Cylindrical"]

        planted = vcat(lines, "    c = topology.coordinates")
        write(copy, join(planted, "\n"), "\n")
        @test _coordinate_hits(copy, "copy") == ["copy:$(length(lines) + 1): .coordinates"]

        planted = vcat(lines, "    PlanarMeshes = coordinates_of(Spherical_)")
        write(copy, join(planted, "\n"), "\n")
        @test isempty(_coordinate_hits(copy))
    end
end
