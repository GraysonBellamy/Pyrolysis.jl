using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: cell_extents, cell_corners
using Pyrolysis.States
using Pyrolysis.Integration: setup

_R(θ) = @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)]

@testset "cell extents against the mean chord's hand values" begin
    L, h = 0.004, 0.0004
    rectangle = (SVector(0.0, 0.0), SVector(L, 0.0), SVector(0.0, h), SVector(L, h))
    @test cell_extents(rectangle) ≈ SVector(L, h) rtol = 1e-14
    # Turned by 45°: the projected area normal to each axis is (L + h)/√2.
    turned = map(p -> _R(π / 4) * p, rectangle)
    @test cell_extents(turned) ≈ fill(L * h * √2 / (L + h), 2) rtol = 1e-13
    # Sheared by half its height: the sides' area vectors are (h, −h/2).
    sheared = (SVector(0.0, 0.0), SVector(L, 0.0), SVector(h / 2, h), SVector(L + h / 2, h))
    @test cell_extents(sheared) ≈ SVector(L, 2L * h / (2L + h)) rtol = 1e-14
    # A trapezoid of height H whose top is half its base.
    H = 0.002
    trapezoid = (SVector(0.0, 0.0), SVector(L, 0.0), SVector(L / 4, H), SVector(3L / 4, H))
    @test cell_extents(trapezoid) ≈ SVector(0.75L, 0.75H) rtol = 1e-14
    # A box of hexahedra, and the same sheared along x with height.
    a, b, c = 0.003, 0.002, 0.001
    box = ntuple(
        q -> SVector(a * ((q - 1) & 1), b * ((q - 1) >> 1 & 1), c * ((q - 1) >> 2 & 1)),
        8,
    )
    @test cell_extents(box) ≈ SVector(a, b, c) rtol = 1e-14
    leaning = map(p -> p + SVector(p[3] / 2, 0.0, 0.0), box)
    # The faces normal to x lean: their area vectors are b(c, 0, −c/2), so
    # P_z = ab + bc/2 and P_x = bc; the volume is unchanged.
    @test cell_extents(leaning) ≈ SVector(a, b, a * b * c / (a * b + b * c / 2)) rtol =
        1e-14
end

@testset "a line's extent is its node distance in every coordinate system" begin
    x = [0.0, 1e-4, 3.5e-4, 7e-4, 1.2e-3, 2.5e-3, 1e-2]
    for coordinates in (Planar(), Cylindrical(), Spherical())
        mesh = line_mesh(x; coordinates)
        topo = mesh.topology
        flat = reduce(vcat, mesh.positions)
        for i = 1:n_cells(topo)
            @test cell_extents(cell_corners(flat, topo, i)) === SVector(x[i+1] - x[i])
        end
        problem = PyrolysisProblem(
            mesh = mesh,
            material = Material(
                name = :inert,
                components = (SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 0.3),),
            ),
            bc_set = BoundaryConditionSet(
                thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
            ),
            T_initial = r -> 500.0,
            ξ_initial = [r -> 800.0],
            tspan = (0.0, 1.0),
        )
        cp = setup(problem; use_ale = true)
        @test cp.def.setup.reference.thickness == diff(x)
    end
end

@testset "the tolerances of a stretched moving mesh of two dimensions" begin
    # Columns 2 mm wide over rows 1, 2, 3 and 4 mm tall: each node's position
    # tolerance along an axis is the share of the narrowest cell around it
    # along that axis, its velocity tolerance that over the first step, and
    # each cell's multiplier tolerance that velocity times its least extent.
    xs = [0.0, 0.002, 0.004, 0.006]
    zs = [0.0, 0.001, 0.003, 0.006, 0.010]
    problem(xs) = PyrolysisProblem(
        mesh = box_mesh(xs, zs),
        material = Material(
            name = :inert,
            components = (SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 0.3),),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = AdiabaticBC(),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    reltol, threshold, dt = 1e-6, 1e-2, 1e-3
    share = reltol * threshold
    potential = setup(
        problem(xs);
        use_ale = true,
        slip = (:left => 1, :right => 1),
        reltol,
        threshold,
        time_scale = dt,
    )
    column = setup(
        problem(xs[1:2]);
        use_ale = true,
        closure = :balance,
        reltol,
        threshold,
        time_scale = dt,
    )
    for cp in (potential, column)
        L = cp.def.layout
        tol = cp.abstol
        nx = length(cp.def.setup.topology.cells) ÷ (length(zs) - 1)
        @test cp.def.setup.reference.thickness ≈
              [min(0.002, zs[j+1] - zs[j]) for j = 1:(length(zs)-1) for i = 1:nx] rtol =
            1e-13
        for b in eachindex(zs), a = 1:(nx+1)
            nd = a + (b - 1) * (nx + 1)
            hz = min(b > 1 ? zs[b] - zs[b-1] : Inf, b < length(zs) ? zs[b+1] - zs[b] : Inf)
            @test tol[position_index(L, nd, 1)] ≈ share * 0.002 rtol = 1e-13
            @test tol[position_index(L, nd, 2)] ≈ share * hz rtol = 1e-13
            if cp === column
                @test tol[velocity_index(L, nd, 1)] ≈ share * 0.002 / dt rtol = 1e-13
                @test tol[velocity_index(L, nd, 2)] ≈ share * hz / dt rtol = 1e-13
            end
        end
        if cp === potential
            for i = 1:n_cells(L)
                e = cp.def.setup.reference.thickness[i]
                @test tol[multiplier_index(L, i)] ≈ share * e^2 / dt rtol = 1e-13
            end
        end
    end
end

@testset "the tolerances at a depth: masses scale, lengths do not: $(energy) form" for energy in
                                                                                       (
    :temperature,
    :enthalpy,
)
    problem(depth) = PyrolysisProblem(
        mesh = box_mesh(
            [0.0, 0.002, 0.004, 0.006],
            [0.0, 0.001, 0.003, 0.006, 0.010];
            cross_section = depth,
        ),
        material = Material(
            name = :inert,
            components = (SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 0.3),),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = AdiabaticBC(),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    kw = (; use_ale = true, slip = (:left => 1, :right => 1), energy_state = energy)
    one = setup(problem(1.0); kw...)
    L = one.def.layout
    inventory = energy_state(L) isa EnthalpyState
    for Θ in (0.5, 3.0)
        cp = setup(problem(Θ); kw...)
        @test cp.def.setup.reference.cross_section == Θ
        @test cp.def.setup.reference.thickness == one.def.setup.reference.thickness
        for i = 1:n_cells(L)
            r = mass_index(L, i, 1)
            @test cp.abstol[r] ≈ Θ * one.abstol[r] rtol = 1e-14
            r = energy_index(L, i)
            inventory ? (@test cp.abstol[r] ≈ Θ * one.abstol[r] rtol = 1e-14) :
            (@test cp.abstol[r] == one.abstol[r])
            r = multiplier_index(L, i)
            @test cp.abstol[r] == one.abstol[r]
        end
        for nd = 1:n_nodes(L), k = 1:2
            r = position_index(L, nd, k)
            @test cp.abstol[r] == one.abstol[r]
        end
    end
end
