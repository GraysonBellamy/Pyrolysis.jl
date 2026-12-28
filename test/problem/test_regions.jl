"""
Regions and interfaces of a problem: every cell lies in exactly one region,
regions give the initial concentrations by component name, interfaces lie
between two regions and tag the interior faces between them, and a problem
rebuilt from its fields equals the original.
"""

using Test
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Problem: initial_fields
using Pyrolysis.Integration: setup

_layered() = Material(
    name = :layered,
    components = (
        SolidComponent(:virgin, ρ = 1190.0, c = 1420.0, k = 0.21),
        SolidComponent(:board, ρ = 260.0, c = 1070.0, k = 0.07),
    ),
    reactions = (),
)

const _L = 0.01
_mesh() = uniform_mesh(_L, 10)
_bcs() = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),))
_regions() = (
    sample = Region(cells = z -> z > 0.006, ξ_initial = (virgin = 1190.0,)),
    board = Region(cells = z -> z <= 0.006, ξ_initial = (board = z -> 260.0 + 1000z,)),
)
_problem(; kw...) = PyrolysisProblem(;
    mesh = _mesh(),
    material = _layered(),
    bc_set = _bcs(),
    tspan = (0.0, 10.0),
    kw...,
)
_message(f) =
    try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

@testset "regions give the initial concentrations" begin
    p = _problem(regions = _regions())
    @test p.mesh.topology.faces == _mesh().topology.faces
    T0, ξ0 = initial_fields(p)
    centres = [(i - 0.5) * _L / 10 for i = 1:10]
    for (i, z) in enumerate(centres)
        @test ξ0[1, i] == (z > 0.006 ? 1190.0 : 0.0)
        @test ξ0[2, i] == (z > 0.006 ? 0.0 : 260.0 + 1000z)
    end
    @test validate_problem(p)
    @test interior_tags(p.mesh.topology) == Symbol[]
    @test occursin("Regions: :sample, :board", sprint(show, MIME"text/plain"(), p))
end

@testset "every cell in exactly one region" begin
    gap = (a = Region(cells = z -> z > 0.006), b = Region(cells = z -> z < 0.004))
    @test occursin("lies in no region", _message(() -> _problem(regions = gap)))
    overlap = (a = Region(cells = z -> z > 0.004), b = Region(cells = z -> z < 0.006))
    @test occursin(
        "lies in the regions :a and :b",
        _message(() -> _problem(regions = overlap)),
    )
    unknown = (a = Region(cells = z -> true, ξ_initial = (wood = 1.0,)),)
    @test occursin(
        ":wood, which is not a component",
        _message(() -> _problem(regions = unknown)),
    )
    @test occursin(
        "give no ξ_initial",
        _message(() -> _problem(regions = _regions(), ξ_initial = [z -> 1.0, z -> 0.0])),
    )
    @test occursin(
        "give the regions",
        _message(() -> _problem(interfaces = (glue = Contact(:sample, :board),))),
    )
end

@testset "interfaces tag the faces between their regions" begin
    p = _problem(
        regions = _regions(),
        interfaces = (glue = Contact(:sample, :board; conductance = 500.0),),
    )
    topo = p.mesh.topology
    @test interior_tags(topo) == [:glue]
    @test interior_faces(topo, :glue) == [7]
    @test boundary_tags(topo) == boundary_tags(_mesh().topology)
    @test p.mesh.positions == _mesh().positions
    @test p.interfaces.glue.conductance == 500.0
    @test interior_faces(topo, :interior) == setdiff(2:10, 7)
    # A region need not be connected: the interface tags every face it shares.
    band = (
        band = Region(cells = z -> 0.003 < z < 0.006),
        rest = Region(cells = z -> !(0.003 < z < 0.006)),
    )
    q = _problem(regions = band, interfaces = (edges = Contact(:band, :rest),))
    @test interior_faces(q.mesh.topology, :edges) == [4, 7]
end

@testset "interface rules" begin
    regions = _regions()
    refused(interfaces) = _message(() -> _problem(; regions, interfaces))
    @test occursin("boundary tag or :interior", refused((top = Contact(:sample, :board),)))
    @test occursin(
        "boundary tag or :interior",
        refused((interior = Contact(:sample, :board),)),
    )
    @test occursin(":wood, which is no region", refused((glue = Contact(:sample, :wood),)))
    @test occursin(
        "two interfaces lie between",
        refused((one = Contact(:sample, :board), two = Contact(:board, :sample))),
    )
    three = (
        a = Region(cells = z -> z < 0.003),
        b = Region(cells = z -> 0.003 <= z < 0.006),
        c = Region(cells = z -> z >= 0.006),
    )
    @test occursin(
        "share no face",
        _message(() -> _problem(regions = three, interfaces = (ac = Contact(:a, :c),))),
    )
    @test_throws ArgumentError Contact(:a, :a)
    @test_throws ArgumentError Contact(:a, :b; conductance = 0.0)
    @test_throws ArgumentError Contact(:a, :b; conductance = NaN)
    @test_throws ArgumentError Contact(:a, :b; gas = :porous)
end

@testset "a problem rebuilt from its fields" begin
    p = _problem(
        regions = _regions(),
        interfaces = (glue = Contact(:sample, :board; gas = :sealed),),
    )
    q = PyrolysisProblem(
        mesh = p.mesh,
        material = p.material,
        bc_set = p.bc_set,
        T_initial = p.T_initial,
        regions = p.regions,
        interfaces = p.interfaces,
        tspan = p.tspan,
        dt_initial = p.dt_initial,
        output_times = p.output_times,
    )
    @test q.mesh.topology.faces == p.mesh.topology.faces
    @test initial_fields(q) == initial_fields(p)
    @test q.interfaces === p.interfaces
    # Rebuilt without its interfaces, the tagged mesh is refused at setup.
    stray = PyrolysisProblem(
        mesh = p.mesh,
        material = p.material,
        bc_set = p.bc_set,
        T_initial = p.T_initial,
        ξ_initial = p.ξ_initial,
        tspan = p.tspan,
    )
    @test occursin(
        "interior faces :glue, which is no interface",
        _message(() -> setup(stray)),
    )
end
