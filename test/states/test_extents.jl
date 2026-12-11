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

@testset "the extents of a meridian section's cells are the chords of its section" begin
    # A box from the axis: every cell's extents are its (Δr, Δz), the cells on
    # the axis included, the axis side being an ordinary side of the section.
    r, z = [0.0, 0.0015, 0.004, 0.0085], [0.0, 0.001, 0.0035]
    mesh = box_mesh(r, z; coordinates = Cylindrical())
    topo = mesh.topology
    flat = reduce(vcat, mesh.positions)
    for i = 1:n_cells(topo)
        a, b = (i - 1) % (length(r) - 1) + 1, (i - 1) ÷ (length(r) - 1) + 1
        @test cell_extents(cell_corners(flat, topo, i)) ≈
              SVector(r[a+1] - r[a], z[b+1] - z[b]) rtol = 1e-14
    end
    # A skewed cell on the axis, corners (0, 0), (3, 0.5), (0, 2), (4, 2.8) mm
    # in tensor order: its section's area is 7.2 mm², the half sums of its
    # sides' |Δz| and |Δr| are 2.8 mm and 4 mm, its extents their quotients.
    corners = [
        SVector(0.0, 0.0),
        SVector(0.003, 0.0005),
        SVector(0.0, 0.002),
        SVector(0.004, 0.0028),
    ]
    skewed = cell_mesh(
        corners,
        [(1, 2, 3, 4)];
        tag = (i, k, s) -> :wall,
        coordinates = Cylindrical(),
    )
    @test length(axis_faces(skewed.topology)) == 1
    @test cell_extents(cell_corners(reduce(vcat, skewed.positions), skewed.topology, 1)) ≈
          SVector(7.2e-6 / 0.0028, 7.2e-6 / 0.004) rtol = 1e-14
end

function _meridian_tolerances()
    # Rings 1, 2 and 3 mm wide from the axis over rows 2, 1 and 2 mm tall:
    # each node's position tolerance along r and along z is the share of the
    # narrowest cell around it along that axis, an axis node's included.
    rs = [0.0, 0.001, 0.003, 0.006]
    zs = [0.0, 0.002, 0.003, 0.005]
    problem(rs) = PyrolysisProblem(
        mesh = box_mesh(rs, zs; coordinates = Cylindrical()),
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
        problem(rs);
        use_ale = true,
        slip = (:right => 1,),
        reltol,
        threshold,
        time_scale = dt,
    )
    column = setup(
        problem(rs[1:2]);
        use_ale = true,
        closure = :balance,
        reltol,
        threshold,
        time_scale = dt,
    )
    for cp in (potential, column)
        L = cp.def.layout
        tol = cp.abstol
        nr = length(cp.def.setup.topology.cells) ÷ (length(zs) - 1)
        @test cp.def.setup.reference.thickness ≈
              [min(rs[a+1] - rs[a], zs[b+1] - zs[b]) for b = 1:(length(zs)-1) for a = 1:nr] rtol =
            1e-13
        for b in eachindex(zs), a = 1:(nr+1)
            nd = a + (b - 1) * (nr + 1)
            hr = min(a > 1 ? rs[a] - rs[a-1] : Inf, a <= nr ? rs[a+1] - rs[a] : Inf)
            hz = min(b > 1 ? zs[b] - zs[b-1] : Inf, b < length(zs) ? zs[b+1] - zs[b] : Inf)
            @test tol[position_index(L, nd, 1)] ≈ share * hr rtol = 1e-13
            @test tol[position_index(L, nd, 2)] ≈ share * hz rtol = 1e-13
            if cp === column
                @test tol[velocity_index(L, nd, 1)] ≈ share * hr / dt rtol = 1e-13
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

@testset "the tolerances of a moving meridian section" begin
    _meridian_tolerances()
end
