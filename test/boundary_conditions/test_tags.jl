"""
Boundary tags carry no privilege: a condition set holds exactly the tags it
names, a tag it leaves unnamed is adiabatic and impermeable, a tag the mesh
does not have is refused, and meshes whose tags are neither `:top` nor
`:bottom` set up and solve.
"""

using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Kernels: ThermalBoundaryKernel
using Pyrolysis.Assembly: residual!
using Pyrolysis.Integration: setup

_slab_material() = Material(
    name = :slab,
    components = (SolidComponent(:solid, ρ = 1000.0, c = 1000.0, k = 0.5, ε = 0.9),),
)

_slab(mesh, bc_set; tspan = (0.0, 20.0)) = PyrolysisProblem(
    mesh = mesh,
    material = _slab_material(),
    bc_set = bc_set,
    T_initial = x -> 300.0,
    ξ_initial = [x -> 1000.0],
    tspan = tspan,
)

_boundary_kernel(cp) = only(k for k in cp.def.kernels if k isa ThermalBoundaryKernel)

_message(f) =
    try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

@testset "a set holds the conditions it names" begin
    set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),))
    @test keys(set.thermal) == (:top,)
    @test isempty(set.mass)
    @test thermal_condition(set, :top) === set.thermal.top
    @test thermal_condition(set, :bottom) isa AdiabaticBC
    @test thermal_condition(set, :left) isa AdiabaticBC
    @test mass_condition(set, :top) isa ImpermeableBC
    empty = BoundaryConditionSet()
    @test isempty(empty.thermal) && isempty(empty.mass)
    @test_throws ArgumentError BoundaryConditionSet(thermal = (top = ImpermeableBC(),))
    @test_throws ArgumentError BoundaryConditionSet(mass = (top = AdiabaticBC(),))
end

@testset "an unnamed tag is adiabatic and impermeable in the kernel" begin
    mesh = uniform_mesh(0.01, 6)
    named = setup(_slab(mesh, BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),))))
    both = setup(
        _slab(
            mesh,
            BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4), bottom = AdiabaticBC())),
        ),
    )
    k1, k2 = _boundary_kernel(named), _boundary_kernel(both)
    @test typeof(k1.patches) == typeof(k2.patches)
    @test [p.tag for p in k1.patches] == [:bottom, :top]
    @test k1.patches[1].bc isa AdiabaticBC
    du1, du2 = zeros(length(named.u0)), zeros(length(both.u0))
    residual!(du1, named.u0, named.def, 0.0, named.ws)
    residual!(du2, both.u0, both.def, 0.0, both.ws)
    @test du1 == du2
end

@testset "a tag the mesh does not have is refused" begin
    mesh = uniform_mesh(0.01, 4)
    left = _slab(
        mesh,
        BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4), left = AdiabaticBC())),
    )
    @test occursin(":left", _message(() -> validate_problem(left)))
    @test occursin(":left", _message(() -> setup(left)))
    wet = _slab(
        mesh,
        BoundaryConditionSet(
            thermal = (top = HeatFluxBC(1e4),),
            mass = (side = ImpermeableBC(),),
        ),
    )
    @test occursin(":side", _message(() -> validate_problem(wet)))
    @test occursin(":side", _message(() -> setup(wet)))
    inner = _slab(mesh, BoundaryConditionSet(thermal = (interior = AdiabaticBC(),)))
    @test occursin(":interior", _message(() -> validate_problem(inner)))
    @test occursin(":interior", _message(() -> setup(inner)))
end

@testset "a line tagged :front and :rear" begin
    x = collect(range(0.0, 0.01; length = 11))
    mesh = line_mesh(x; bottom = :rear, top = :front)
    p = _slab(mesh, BoundaryConditionSet(thermal = (front = HeatFluxBC(2e4),)))
    @test validate_problem(p)
    sol = solve(p)
    @test sol.retcode === :Success
    @test sort!(collect(keys(sol.boundary_T))) == [:front, :rear]
    @test sol.boundary_T[:front][end] > sol.boundary_T[:rear][end] > 300.0
    @test issorted(sol.T[:, end])
end

@testset "a quadrilateral mesh without :top or :bottom" begin
    positions = [SVector(x, z) for z in (0.0, 0.01) for x in (0.0, 0.01, 0.02)]
    cells = [(1, 2, 4, 5), (2, 3, 5, 6)]
    tag(i, k, s) = k == 2 && s == 1 ? :hot : :cold
    mesh = cell_mesh(positions, cells; tag)
    @test boundary_tags(mesh.topology) == [:cold, :hot]
    @test isempty(mesh.topology.pinned)
    @test cell_mesh(
        positions,
        cells;
        tag = (i, k, s) -> k == 2 && s == 0 ? :bottom : :side,
    ).topology.pinned == [1, 2, 3]
    p = _slab(mesh, BoundaryConditionSet(thermal = (hot = HeatFluxBC(2e4),)))
    @test validate_problem(p)
    cp = setup(p)
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    @test all(isfinite, du)
    kernel = _boundary_kernel(cp)
    @test [p.tag for p in kernel.patches] == [:cold, :hot]
    @test kernel.patches[1].bc isa AdiabaticBC
end
