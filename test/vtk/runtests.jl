# The VTK writer, the extension on WriteVTK: a fixed and a moving slab of
# quadrilaterals, a fixed meridian section of a cylinder, a fixed box of
# hexahedra and a slab whose depth follows a lateral shrinkage law are solved,
# written and read back, the field data naming each mesh's coordinate system and
# each snapshot's measure; a line is refused; without WriteVTK
# the call names the package to load; JET analyses the extension's methods at
# the solutions' types.
#
# Run:  julia --project=test/vtk test/vtk/runtests.jl [DIR]
# The files go to DIR when it is given, with `expected.json`, the figures
# `paraview_check.py` asserts (`pvpython test/vtk/paraview_check.py DIR`);
# otherwise to a temporary directory.
using Test
using JET
using StaticArrays
using WriteVTK
using Pyrolysis
using Pyrolysis.Meshes: MeshGeometry, geometry!, n_cells, n_nodes

include(joinpath(@__DIR__, "..", "helpers", "lateral_law.jl"))

const EXT = Base.get_extension(Pyrolysis, :PyrolysisVTKExt)
const DIR = isempty(ARGS) ? mktempdir() : mkpath(abspath(ARGS[1]))

# A char-forming solid whose gas does not move.
function _wood()
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 0.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(name = :wood, components = (virgin, char, gas), reactions = (rxn,))
end

const ADIABATIC = AdiabaticBC()
_top() = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0)

# A 2 cm × 1 cm slab of 4 × 3 cells, distorted smoothly inside a fixed outline,
# heated on top, its sides adiabatic.
_inside(x) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)
_slab() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 4);
        transform = _inside,
    ),
    material = _wood(),
    bc_set = BoundaryConditionSet(
        thermal = (top = _top(), bottom = ADIABATIC, left = ADIABATIC, right = ADIABATIC),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
    output_times = [0.0, 0.5, 1.0],
)

# The meridian section `(r, z)` of a cylinder of radius 1 cm and height 1 cm,
# 3 × 3 cells from the axis, heated on its side and on top, the full turn.
const R, H = 0.01, 0.01
_cylinder() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, R; length = 4),
        range(0.0, H; length = 4);
        coordinates = Cylindrical(),
    ),
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = (top = _top(), right = _top())),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
    output_times = [0.0, 0.5, 1.0],
)

# A box of 2 × 2 × 3 hexahedra, sheared (its faces stay planes), heated on
# top, its sides adiabatic.
_box() = PyrolysisProblem(
    mesh = box_mesh(
        [0.0, 0.01, 0.02],
        [0.0, 0.01, 0.02],
        [0.0, 0.002, 0.005, 0.01];
        transform = x -> SVector(x[1] + 0.5 * x[3], x[2] + 0.25 * x[3], x[3]),
        fixed = true,
    ),
    material = _wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _top(),
            bottom = ADIABATIC,
            left = ADIABATIC,
            right = ADIABATIC,
            front = ADIABATIC,
            back = ADIABATIC,
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[3],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
    output_times = [0.0, 0.5, 1.0],
)

# A 2 cm × 1 cm slab of 4 × 3 cells under a lateral shrinkage law: its depth falls
# from 1 m as it chars.
_shrinking_slab() =
    lateral_section(box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4)))

const CASES = (
    (name = "slab", D = 2, sol = solve(_slab(); dt = 1e-3)),
    (
        name = "moving_slab",
        D = 2,
        sol = solve(
            _slab();
            use_ale = true,
            closure = :potential,
            slip = (:left => 1, :right => 1),
            dt = 1e-3,
        ),
    ),
    (name = "cylinder", D = 2, sol = solve(_cylinder(); dt = 1e-3)),
    (name = "box", D = 3, sol = solve(_box(); dt = 1e-3)),
    (
        name = "shrinking_slab",
        D = 2,
        sol = solve(_shrinking_slab(); use_ale = true, dt = 1e-3, saveat = [0.0, 0.5, 1.0]),
    ),
)
const NAMES = ("wood", "char", "gas")
const ARRAYS = ["T"; ["xi_$n" for n in NAMES]; ["m_$n" for n in NAMES]; "active"]
const EVERY = (:T, :ξ, :m, :P, :φ, :p)
const ALL_ARRAYS =
    ["T"; ["xi_$n" for n in NAMES]; ["m_$n" for n in NAMES]; "P"; "phi"; "p_gas"; "active"]

# The text of a `.vtu` before its appended data, if any.
function _xml(path)
    bytes = read(path)
    r = findfirst(codeunits("<AppendedData"), bytes)
    return String(r === nothing ? bytes : bytes[1:(first(r)-1)])
end
_attribute(s, name) = match(Regex("\\b$name=\"([^\"]*)\""), s)[1]

# The `DataArray`s of `xml` in order: each one's name and, written as ASCII,
# its values.
function _arrays(xml)
    out = Pair{String,Vector{Float64}}[]
    for m in eachmatch(r"<DataArray([^>]*?)(?:/>|>([^<]*)</DataArray>)"s, xml)
        values = m[2] === nothing ? Float64[] : parse.(Float64, split(m[2]))
        push!(out, _attribute(m[1], "Name") => values)
    end
    return out
end
_cell_arrays(xml) = _arrays(match(r"<CellData[^>]*>(.*)</CellData>"s, xml)[1])
_cell_data(xml) = Dict(_cell_arrays(xml))
_cell_names(xml) = first.(_cell_arrays(xml))

# The time index's times and files, in order.
function _collection(path)
    s = read(path, String)
    sets = collect(eachmatch(r"<DataSet([^>]*)/>", s))
    return [parse(Float64, _attribute(m[1], "timestep")) for m in sets],
    [_attribute(m[1], "file") for m in sets]
end

# The total measure of the cells at snapshot `s` as ParaView takes it from the
# file: their area [m²] in the plane of the file (a planar section's whatever its
# depth, the volume at a depth of 1 m; a meridian section's own area, not the volume
# of revolution) or their volume [m³].
function _measure(sol, s)
    topo = sol.definition.setup.topology
    topo.coordinates isa Cylindrical && return sum(c -> _section_area(s.x, c), topo.cells)
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, s.x), 1.0, topo)
    return sum(g.cell_volume)
end

# A quadrilateral's area from its corners in tensor order (the shoelace sum
# over the corners taken counter-clockwise).
function _section_area(x, cell)
    p = map(a -> x[cell.nodes[a]], (1, 2, 4, 3))
    twice = sum(q -> p[q][1] * p[mod1(q + 1, 4)][2] - p[mod1(q + 1, 4)][1] * p[q][2], 1:4)
    return twice / 2
end

# The field data of a `.vtu` written as text: the name `coordinates` holds and
# the value of `cross_section`.
function _field_data(xml)
    fd = match(r"<FieldData>(.*)</FieldData>"s, xml)[1]
    name =
        match(r"<Array type=\"String\" Name=\"coordinates\"[^>]*>\s*(\S+)\s*</Array>"s, fd)[1]
    return name, Dict(_arrays(fd))["cross_section"]
end

_json(x::AbstractString) = "\"" * x * "\""
_json(x::Integer) = string(x)
_json(x::AbstractFloat) = repr(Float64(x))
_json(v::AbstractVector) = "[" * join(map(_json, v), ", ") * "]"
_json(nt::NamedTuple) =
    "{" * join(["\"$k\": $(_json(v))" for (k, v) in pairs(nt)], ", ") * "}"

@testset "the extension on WriteVTK" begin
    @test EXT isa Module
    @test which(write_vtk, (PyrolysisSolution, String)).module === EXT
    @test which(write_vtk, (PyrolysisSolution, Int)).module === Pyrolysis.Outputs
    @test length(methods(write_vtk)) == 2
    fallback, method = sort(collect(methods(write_vtk)); by = m -> m.module === EXT)
    @test !Base.isambiguous(fallback, method)
    # A component's name in an array name: as it is in ASCII, else its index.
    @test EXT._ascii_name((name = :char,), 2) == "char"
    @test EXT._ascii_name((name = :β_char,), 2) == "2"
end

@testset "the meridian section's area" begin
    sol = CASES[3].sol
    @test sol.definition.setup.topology.coordinates isa Cylindrical
    for k in eachindex(snapshot_times(sol))
        @test _measure(sol, snapshot(sol, k)) ≈ R * H rtol = 1e-14
    end
end

@testset "the solutions move where they should" begin
    for c in CASES
        @test c.sol.retcode === :Success
        @test snapshot_times(c.sol) == [0.0, 0.5, 1.0]
    end
    x0, x1 = snapshot(CASES[2].sol, 1).x, snapshot(CASES[2].sol, 3).x
    @test maximum(maximum(abs, a - b) for (a, b) in zip(x0, x1)) > 1e-5
    @test snapshot(CASES[1].sol, 3).x == snapshot(CASES[1].sol, 1).x
    # The depth of the slab under the lateral shrinkage law falls at every saved time;
    # every other mesh keeps its measure.
    depths = [[snapshot(c.sol, k).cross_section for k = 1:3] for c in CASES]
    @test depths[5][1] == 1.0 && depths[5][1] > depths[5][2] > depths[5][3]
    for (c, depth) in zip(CASES[1:4], depths)
        @test all(==(c.sol.definition.setup.topology.cross_section), depth)
    end
end

const EXPECTED = []

@testset "write_vtk: $(c.name)" for c in CASES
    sol = c.sol
    topo = sol.definition.setup.topology
    n, nn = n_cells(topo), n_nodes(topo)
    times = snapshot_times(sol)
    corners = c.D == 2 ? (1, 2, 4, 3) : (1, 2, 4, 3, 5, 6, 8, 7)
    coordinates = string(nameof(typeof(topo.coordinates)))

    # The default files: compressed binary data appended to each file.
    files = write_vtk(sol, joinpath(DIR, c.name))
    @test files == [
        joinpath(DIR, "$(c.name).pvd")
        [joinpath(DIR, "$(c.name)_$k.vtu") for k in eachindex(times)]
    ]
    t, vtus = _collection(files[1])
    @test t == times
    @test vtus == ["$(c.name)_$k.vtu" for k in eachindex(times)]
    for k in eachindex(times)
        xml = _xml(files[k+1])
        @test _attribute(xml, "type") == "UnstructuredGrid"
        @test _attribute(xml, "compressor") == "vtkZLibDataCompressor"
        @test parse(Int, _attribute(xml, "NumberOfCells")) == n
        @test parse(Int, _attribute(xml, "NumberOfPoints")) == nn
        @test _cell_names(xml) == ARRAYS
        # The field data: the coordinate system's name and the measure.
        fd = match(r"<FieldData>(.*)</FieldData>"s, xml)[1]
        @test occursin(r"<Array type=\"String\" Name=\"coordinates\""s, fd)
        @test occursin(r"<DataArray type=\"Float64\" Name=\"cross_section\""s, fd)
    end

    # The same as ASCII, read back value by value against the snapshots.
    mkpath(joinpath(DIR, "ascii"))
    ascii_files =
        write_vtk(sol, joinpath(DIR, "ascii", c.name); append = false, ascii = true)
    @test _collection(ascii_files[1])[1] == times
    for k in eachindex(times)
        s = snapshot(sol, k)
        xml = _xml(ascii_files[k+1])
        arrays = Dict(_arrays(xml))
        @test arrays["Points"] == reduce(vcat, [[x; zeros(3 - c.D)] for x in s.x])
        @test arrays["connectivity"] ==
              [cell.nodes[a] - 1 for cell in topo.cells for a in corners]
        @test arrays["offsets"] == length(corners) .* (1:n)
        @test arrays["types"] == fill(c.D == 2 ? 9 : 12, n)
        data = _cell_data(xml)
        @test _cell_names(xml) == ARRAYS
        @test isequal(data["T"], s.T)
        for (j, name) in enumerate(NAMES)
            @test isequal(data["xi_$name"], s.ξ[j, :])
            @test data["m_$name"] == s.m[j, :]
        end
        @test data["active"] == s.active
        @test _field_data(xml) == (coordinates, [s.cross_section])
    end
    # Under the lateral shrinkage law the last file's measure is not the mesh's.
    if c.name == "shrinking_slab"
        @test _field_data(_xml(ascii_files[end]))[2] != [topo.cross_section]
    end

    # Every field: the pore state besides, the partial pressure of the gas
    # alone, each array the snapshot's, the closed gas's pressure in every
    # live cell.
    every = write_vtk(
        sol,
        joinpath(DIR, "ascii", c.name * "_every");
        fields = EVERY,
        append = false,
        ascii = true,
    )
    for k in eachindex(times)
        s = snapshot(sol, k)
        xml = _xml(every[k+1])
        @test _cell_names(xml) == ALL_ARRAYS
        data = _cell_data(xml)
        @test isequal(data["P"], s.P)
        @test isequal(data["phi"], s.φ)
        @test isequal(data["p_gas"], s.p[3, :])
        @test all(>(0), data["P"]) && data["p_gas"] == data["P"]
        @test all(x -> 0 < x < 1, data["phi"])
        @test isequal(data["T"], s.T)
    end

    # A subset of the fields, and the path given with its extension.
    some = write_vtk(sol, joinpath(DIR, "ascii", c.name * "_T.pvd"); fields = (:T,))
    @test some[1] == joinpath(DIR, "ascii", c.name * "_T.pvd")
    @test _cell_names(_xml(some[2])) == ["T", "active"]

    # The figures the ParaView check asserts, the measure file by file.
    live_T = [filter(isfinite, snapshot(sol, k).T) for k in eachindex(times)]
    figures = (
        name = c.name,
        pvd = "$(c.name).pvd",
        dimension = c.D,
        coordinates = coordinates,
        cross_section = [snapshot(sol, k).cross_section for k in eachindex(times)],
        cells = n,
        points = nn,
        arrays = sort(ARRAYS),
        times = times,
        T_min = minimum.(live_T),
        T_max = maximum.(live_T),
        measure = [_measure(sol, snapshot(sol, k)) for k in eachindex(times)],
    )
    push!(EXPECTED, figures)
    for k in eachindex(times)
        println(
            "$(c.name) t $(times[k]) cells $n points $nn measure $(figures.measure[k]) ",
            "T $(figures.T_min[k]) $(figures.T_max[k])",
        )
    end
end

open(joinpath(DIR, "expected.json"), "w") do io
    println(io, "[")
    println(io, join(map(_json, EXPECTED), ",\n"))
    println(io, "]")
end
println("files in ", DIR)

@testset "refusals" begin
    # A line: the first of the package's precompile workloads.
    line = Pyrolysis._precompile_workloads()[1][2]()
    @test_throws "a line's fields are sol.T and get_profile" write_vtk(
        line,
        joinpath(DIR, "line"),
    )
    @test_throws "unknown field :q; write_vtk writes :T, :ξ, :m, :P, :φ and :p" write_vtk(
        CASES[1].sol,
        joinpath(DIR, "q");
        fields = (:q,),
    )
    @test !isfile(joinpath(DIR, "q.pvd"))
end

# The package's own method, in the main test environment, which has no WriteVTK.
@testset "without WriteVTK the call names the package to load" begin
    script = """
    using Pyrolysis
    Base.get_extension(Pyrolysis, :PyrolysisVTKExt) === nothing || error("the extension is loaded")
    try
        write_vtk(Pyrolysis._precompile_workloads()[1][2](), "never")
    catch e
        print(sprint(showerror, e))
    end
    """
    project = normpath(joinpath(@__DIR__, ".."))
    out =
        read(`$(Base.julia_cmd()) --project=$project --startup-file=no -e $script`, String)
    @test out ==
          "load WriteVTK (`using WriteVTK`) to write VTK files; " *
          "write_vtk(sol, path) takes the path as a string"
end

# JET on the extension's methods at the concrete types of each solution, the
# default and the ASCII keywords; reports are those of the extension's code.
@testset "JET on the extension: $(c.name)" for c in CASES
    path = joinpath(DIR, "jet")
    @test_call target_modules = (EXT,) write_vtk(c.sol, path)
    @test_call target_modules = (EXT,) write_vtk(c.sol, path; append = false, ascii = true)
    @test_call target_modules = (EXT,) write_vtk(c.sol, path; fields = EVERY)
end
