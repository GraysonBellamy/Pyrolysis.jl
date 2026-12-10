using Test
using LinearAlgebra
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States: energy_index
using Pyrolysis.Outputs: locate_probes, _contour

# A char-forming solid whose gas does not move: the path of a mesh of more
# than one dimension carries no gas transport.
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
_inert() = Material(
    name = :inert,
    components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
)

const _SLIP = (:left => 1, :right => 1)

# A 2 cm × 1 cm slab, distorted smoothly inside a fixed outline, heated on top.
_inside(x::SVector{2}) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)
_sides() = (
    top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),
    bottom = AdiabaticBC(),
    left = AdiabaticBC(),
    right = AdiabaticBC(),
)
_example() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 4);
        transform = _inside,
    ),
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = _sides()),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
)

# An inert slab on the mesh `mesh`, heated on top, over a short span.
_inert_on(mesh; tend = 0.2) = PyrolysisProblem(
    mesh = mesh,
    material = _inert(),
    bc_set = BoundaryConditionSet(
        thermal = (;
            top = HeatFluxBC(2e4),
            bottom = AdiabaticBC(),
            (
                t => AdiabaticBC() for
                t in boundary_tags(mesh.topology) if !(t in (:top, :bottom))
            )...,
        ),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, tend),
    output_times = [0.0, tend],
)

# The bilinear map of the quadrilateral with corners `p` (tensor order) at the
# local coordinates `ξ`, written out.
_bilinear(p, ξ) =
    (1 - ξ[1]) * (1 - ξ[2]) * p[1] +
    ξ[1] * (1 - ξ[2]) * p[2] +
    (1 - ξ[1]) * ξ[2] * p[3] +
    ξ[1] * ξ[2] * p[4]

_corners(x, topo, i) = map(nd -> x[nd], topo.cells[i].nodes)

# Snapshot `k` of `sol` holding the cell temperatures `a + b·c` at its own
# cell centres `c` (the temperature form, whose energy unknown is the
# temperature).
function _linear_T!(sol, k, a, b)
    centres = snapshot(sol, k).cell_centers
    u = sol.snapshots.states[k]
    for i in eachindex(centres)
        u[energy_index(sol.definition.layout, i)] = a + dot(b, centres[i])
    end
    return sol
end

@testset "a point's cell and local coordinates on a distorted mesh" begin
    mesh = _example().mesh
    topo = mesh.topology
    x0 = reinterpret(Float64, mesh.positions)
    for i = 1:n_cells(topo), ξ in ((0.3, 0.7), (0.9, 0.1), (0.5, 0.5), (0.02, 0.98))
        point = _bilinear(_corners(mesh.positions, topo, i), ξ)
        found = only(locate_probes(topo, x0, (p = point,)))
        @test found.cell == i
        @test maximum(abs, found.coordinates .- ξ) <= 1e-12
        @test found.point == collect(point)
    end
    # A hexahedral box with a moved corner.
    box = box_mesh(
        [0.0, 0.01, 0.02],
        [0.0, 0.01],
        [0.0, 0.004, 0.01];
        transform = x -> x + SVector(0.001x[3] / 0.01, 0.0005x[1] / 0.02, 0.0),
    )
    xb = reinterpret(Float64, box.positions)
    for i = 1:n_cells(box.topology)
        p = _corners(box.positions, box.topology, i)
        ξ = (0.25, 0.6, 0.85)
        N = (
            (1 - ξ[1]) * (1 - ξ[2]) * (1 - ξ[3]),
            ξ[1] * (1 - ξ[2]) * (1 - ξ[3]),
            (1 - ξ[1]) * ξ[2] * (1 - ξ[3]),
            ξ[1] * ξ[2] * (1 - ξ[3]),
            (1 - ξ[1]) * (1 - ξ[2]) * ξ[3],
            ξ[1] * (1 - ξ[2]) * ξ[3],
            (1 - ξ[1]) * ξ[2] * ξ[3],
            ξ[1] * ξ[2] * ξ[3],
        )
        point = sum(N[a] * p[a] for a = 1:8)
        found = only(locate_probes(box.topology, xb, (p = point,)))
        @test found.cell == i
        @test maximum(abs, found.coordinates .- ξ) <= 1e-12
    end
    # Points outside, and a point of the wrong dimension.
    @test_throws "lies in no cell of the mesh" locate_probes(
        topo,
        x0,
        (p = (0.021, 0.005),),
    )
    @test_throws "lies in no cell of the mesh" locate_probes(topo, x0, (p = (0.01, -1e-6),))
    @test_throws "has 3 coordinates" locate_probes(topo, x0, (p = (0.01, 0.005, 0.0),))
end

@testset "probes recorded at every output time, $(name), $(energy) form" for (name, kw) in
                                                                             (
        ("fixed", (;)),
        ("moving between slip walls", (; use_ale = true, slip = _SLIP)),
    ),
    energy in (:temperature, :enthalpy)

    points = (centre = (0.0123, 0.0047), corner = (0.0, 0.0), top = [0.017, 0.01])
    sol = solve(_example(); energy_state = energy, probes = points, kw...)
    @test sol.retcode === :Success
    @test snapshot_times(sol) == sol.t
    @test Set(keys(sol.probes)) == Set(keys(points))
    x0 = reinterpret(Float64, _example().mesh.positions)
    for (name, point) in pairs(points)
        p = sol.probes[name]
        where = only(locate_probes(_example().mesh.topology, x0, (q = point,)))
        @test p.point == collect(Float64, point)
        @test p.cell == where.cell
        @test p.coordinates == where.coordinates
        @test length(p.T) == length(sol.t)
        @test size(p.ξ) == (3, length(sol.t))
        for k in eachindex(sol.t)
            s = snapshot(sol, k)
            if energy === :temperature
                @test p.T[k] == s.T[p.cell]
                @test p.ξ[:, k] == s.ξ[:, p.cell]
            else
                @test p.T[k] ≈ s.T[p.cell] rtol = 1e-12
                @test p.ξ[:, k] ≈ s.ξ[:, p.cell] rtol = 1e-12
            end
            # Without interpolation a probe is its cell's value.
            @test probe(sol, :T, point; snapshot = k) == s.T[p.cell]
            @test probe(sol, :ξ, point; snapshot = k) == s.ξ[:, p.cell]
            @test probe(sol, :ξ2, point; snapshot = k) == s.ξ[2, p.cell]
            @test probe(sol, :m3, point; snapshot = k) == s.m[3, p.cell]
        end
    end
    # The heated top warms the probe under it.
    @test sol.probes[:top].T[end] > sol.probes[:top].T[1]
end

@testset "a linear field is exact with interpolate = true: $(name)" for (name, kw) in (
    ("fixed", (;)),
    ("moving between slip walls", (; use_ale = true, slip = _SLIP)),
)
    sol = solve(_example(); kw...)
    topo = _example().mesh.topology
    x0 = reinterpret(Float64, _example().mesh.positions)
    a, b = 500.0, SVector(1.2e4, -3.4e4)
    for k in (1, length(sol.t))
        _linear_T!(sol, k, a, b)
        s = snapshot(sol, k)
        for point in ((0.0123, 0.0047), (0.0003, 0.0002), (0.0199, 0.0099), (0.008, 0.006))
            where = only(locate_probes(topo, x0, (q = point,)))
            # The point's position at the snapshot: its local coordinates
            # mapped through the snapshot's nodes.
            at = _bilinear(_corners(s.x, topo, where.cell), where.coordinates)
            exact = a + dot(b, at)
            @test abs(probe(sol, :T, point; snapshot = k, interpolate = true) - exact) <=
                  1e-12 * abs(exact)
        end
        # A segment across the slab, each point a probe.
        lp = line_profile(
            sol,
            :T,
            (0.0, 0.0031),
            (0.02, 0.0071);
            n = 9,
            snapshot = k,
            interpolate = true,
        )
        @test lp.distance ≈ range(0.0, hypot(0.02, 0.004); length = 9) rtol = 1e-14
        for (p, v) in zip(lp.points, lp.values)
            where = only(locate_probes(topo, x0, (q = p,)))
            at = _bilinear(_corners(s.x, topo, where.cell), where.coordinates)
            @test abs(v - (a + dot(b, at))) <= 1e-12 * abs(v)
        end
    end
    # On a fixed mesh the position at the snapshot is the point itself.
    if isempty(kw)
        p = (0.0123, 0.0047)
        @test probe(sol, :T, p; snapshot = 1, interpolate = true) ≈ a + dot(b, SVector(p)) rtol =
            1e-13
    end
end

@testset "a column one cell wide: the cell's value" begin
    mesh = box_mesh([0.0, 0.01], collect(range(0.0, 0.01; length = 5)))
    sol = solve(_inert_on(mesh))
    _linear_T!(sol, 2, 400.0, SVector(0.0, 1e4))
    s = snapshot(sol, 2)
    point = (0.004, 0.0062)
    cell = only(
        locate_probes(mesh.topology, reinterpret(Float64, mesh.positions), (p = point,)),
    ).cell
    @test probe(sol, :T, point; snapshot = 2, interpolate = true) == s.T[cell]
end

@testset "a profile across the 2D example against the cell values" begin
    sol = solve(_example())
    topo = _example().mesh.topology
    x0 = reinterpret(Float64, _example().mesh.positions)
    k = length(sol.t)
    s = snapshot(sol, k)
    lp = line_profile(sol, :T, (0.0, 0.0052), (0.02, 0.0052); n = 41, snapshot = k)
    @test length(lp.points) == length(lp.values) == length(lp.distance) == 41
    @test lp.distance[1] == 0.0
    @test lp.distance[end] ≈ 0.02 rtol = 1e-15
    cells = [only(locate_probes(topo, x0, (q = p,))).cell for p in lp.points]
    @test lp.values == s.T[cells]
    # The profile crosses every column of the slab.
    @test length(unique(cells)) == 4
    # A matrix field: one column per point.
    lξ = line_profile(sol, :ξ, (0.0, 0.0052), (0.02, 0.0052); n = 5, snapshot = k)
    @test size(lξ.values) == (3, 5)
    @test_throws "lies in no cell" line_profile(
        sol,
        :T,
        (0.0, 0.005),
        (0.03, 0.005);
        snapshot = k,
    )
    @test_throws "needs n ≥ 2" line_profile(
        sol,
        :T,
        (0.0, 0.005),
        (0.01, 0.005);
        n = 1,
        snapshot = k,
    )
    @test_throws "unknown field" probe(sol, :q, (0.01, 0.005); snapshot = k)
    @test_throws "names component 4 of 3" probe(sol, :ξ4, (0.01, 0.005); snapshot = k)
    @test_throws BoundsError probe(sol, :T, (0.01, 0.005); snapshot = k + 1)
end

@testset "the distribution of a tag against its series, $(name), $(energy) form" for (
        name,
        kw,
    ) in (
        ("fixed", (;)),
        ("moving between slip walls", (; use_ale = true, slip = _SLIP)),
    ),
    energy in (:temperature, :enthalpy)

    sol = solve(_example(); energy_state = energy, kw...)
    for k in (1, length(sol.t)), tag in (:top, :bottom, :left, :right)
        d = boundary_distribution(sol, tag; snapshot = k)
        @test d.t == sol.t[k]
        @test length(d.faces) ==
              length(d.center) ==
              length(d.area) ==
              length(d.T) ==
              (tag in (:left, :right) ? 3 : 4)
        A = sum(d.area)
        @test A ≈ sol.boundary_area[tag][k] rtol = 1e-14
        @test sum(d.T .* d.area) / A ≈ sol.boundary_T[tag][k] rtol = 1e-12
        q = sol.boundary_heat_flux[tag].net[k]
        @test abs(sum(d.heat_flux .* d.area) / A - q) <= 1e-12 * max(abs(q), 1.0)
        @test all(iszero, d.mass_flux)
        @test sol.boundary_mass_flux[tag][k] == 0
        # The face centres along the tag's outward normal: the tag's position.
        n̄ =
            Dict(:top => (0, 1), :bottom => (0, -1), :left => (-1, 0), :right => (1, 0))[tag]
        along = [c[1] * n̄[1] + c[2] * n̄[2] for c in d.center]
        position = sol.boundary_position[tag]
        @test sum(along .* d.area) / A ≈ position.mean[k] rtol = 1e-12 atol = 1e-15
        @test minimum(along) == position.min[k]
        @test maximum(along) == position.max[k]
    end
    @test_throws "is not a boundary tag" boundary_distribution(sol, :front; snapshot = 1)
end

@testset "a fixed hexahedral box: probes and distributions" begin
    mesh = box_mesh(
        [0.0, 0.01, 0.02],
        [0.0, 0.01, 0.02],
        collect(range(0.0, 0.01; length = 4)),
    )
    sol = solve(_inert_on(mesh); probes = (inside = (0.013, 0.006, 0.004),))
    @test sol.retcode === :Success
    p = sol.probes[:inside]
    @test p.T[end] == snapshot(sol, length(sol.t)).T[p.cell]
    a, b = 350.0, SVector(1e3, -2e3, 5e3)
    _linear_T!(sol, 2, a, b)
    for point in ((0.013, 0.006, 0.004), (0.001, 0.019, 0.0095))
        @test probe(sol, :T, point; snapshot = 2, interpolate = true) ≈
              a + dot(b, SVector(point)) rtol = 1e-13
    end
    d = boundary_distribution(sol, :top; snapshot = 2)
    @test length(d.faces) == 4
    @test sum(d.area) ≈ 4e-4 rtol = 1e-14
    @test_throws "a mesh of two dimensions; this mesh has 3" contour(
        sol,
        :T,
        310.0;
        snapshot = 2,
    )
end

# The endpoints of the line `a + b·x = level` on the rectangle [0, L] × [0, H].
function _ends(a, b, level, L, H)
    out = SVector{2,Float64}[]
    for x in (0.0, L)
        y = (level - a - b[1] * x) / b[2]
        0 <= y <= H && push!(out, SVector(x, y))
    end
    for y in (0.0, H)
        x = (level - a - b[2] * y) / b[1]
        0 < x < L && push!(out, SVector(x, y))
    end
    return out
end

@testset "the contour of a linear field: $(name)" for (name, mesh) in (
    ("uniform", box_mesh(range(0.0, 0.02; length = 9), range(0.0, 0.01; length = 5))),
    (
        "stretched",
        box_mesh(
            0.02 .* (range(0.0, 1.0; length = 9) .^ 1.7),
            0.01 .* (range(0.0, 1.0; length = 6) .^ 1.4),
        ),
    ),
    ("distorted", _example().mesh),
)
    sol = solve(_inert_on(mesh))
    a, b = 300.0, SVector(4e3, 6e3)
    _linear_T!(sol, 2, a, b)
    for level in (310.0, 333.3, 381.7)
        lines = contour(sol, :T, level; snapshot = 2)
        @test length(lines) == 1
        line = only(lines)
        # Every point on the level set, and the ends where the line leaves
        # the rectangle, boundary cells included.
        @test all(p -> abs(a + dot(b, p) - level) <= 1e-12 * level, line)
        ends = _ends(a, b, level, 0.02, 0.01)
        @test length(ends) == 2
        near(p, q) = maximum(abs, p - q) <= 1e-12 * 0.02
        @test (near(line[1], ends[1]) && near(line[end], ends[2])) ||
              (near(line[1], ends[2]) && near(line[end], ends[1]))
        # Straight: every point on the segment between the ends.
        e = ends[2] - ends[1]
        @test all(p -> abs(e[1] * (p-ends[1])[2] - e[2] * (p-ends[1])[1]) <= 1e-15, line)
    end
    # A level outside the field's range draws nothing.
    @test isempty(contour(sol, :T, 1e4; snapshot = 2))
    @test_throws "a scalar field" contour(sol, :ξ, 1.0; snapshot = 2)
end

@testset "a closed contour" begin
    mesh = box_mesh(range(-0.01, 0.01; length = 21), range(-0.01, 0.01; length = 21))
    sol = solve(_inert_on(mesh))
    s = snapshot(sol, 2)
    u = sol.snapshots.states[2]
    for i in eachindex(s.cell_centers)
        c = s.cell_centers[i]
        u[energy_index(sol.definition.layout, i)] = 300.0 + 1e6 * (c[1]^2 + c[2]^2)
    end
    line = only(contour(sol, :T, 330.0; snapshot = 2))
    @test line[1] == line[end]
    r = [hypot(p...) for p in line]
    @test all(x -> abs(x - sqrt(30.0 / 1e6)) < 2e-4, r)
end

@testset "a saddle cell resolved by its value" begin
    mesh = box_mesh([0.0, 1.0], [0.0, 1.0])
    # Corners in tensor order: (0, 0), (1, 0), (0, 1), (1, 1).
    nodal = [1.0, 0.0, 0.0, 1.0]
    above = _contour(mesh.topology, mesh.positions, nodal, [0.8], [true], 0.5)
    below = _contour(mesh.topology, mesh.positions, nodal, [0.2], [true], 0.5)
    pieces(lines) = Set(Set(Tuple.(l)) for l in lines)
    # The cell's value above the level joins the corners above it through the
    # cell: the corners below are cut off.
    @test pieces(above) ==
          Set([Set([(0.5, 0.0), (1.0, 0.5)]), Set([(0.5, 1.0), (0.0, 0.5)])])
    @test pieces(below) ==
          Set([Set([(0.5, 0.0), (0.0, 0.5)]), Set([(1.0, 0.5), (0.5, 1.0)])])
end

@testset "refusals" begin
    # A prescribed mesh velocity moves the mesh over the solid.
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 5))
    problem = _inert_on(mesh)
    @test_throws "probes is refused under a prescribed mesh velocity" solve(
        problem;
        use_ale = true,
        correction = PrescribedCorrection((x, t) -> SVector(0.0, -0.1x[2])),
        probes = (p = (0.01, 0.005),),
    )
    cp = setup(
        problem;
        use_ale = true,
        correction = PrescribedCorrection((x, t) -> SVector(0.0, -0.1x[2])),
    )
    @test_throws "probes is refused under a prescribed mesh velocity" integrate(
        cp;
        probes = (p = (0.01, 0.005),),
    )
    @test_throws "lies in no cell of the mesh" solve(problem; probes = (p = (0.03, 0.005),))
    @test_throws "lies in no cell of the mesh" integrate(
        setup(problem);
        probes = (p = (0.03, 0.005),),
    )
    # A line holds its fields at every saved time.
    line = _inert_on(uniform_mesh(0.01, 5))
    @test_throws "probes is refused on a line" solve(line; probes = (p = (0.005,),))
    sol = solve(line)
    @test isempty(sol.probes)
    for f in (
        () -> probe(sol, :T, (0.005,); snapshot = 1),
        () -> line_profile(sol, :T, (0.0,), (0.01,); snapshot = 1),
        () -> boundary_distribution(sol, :top; snapshot = 1),
        () -> contour(sol, :T, 300.0; snapshot = 1),
    )
        @test_throws "reads the snapshots of a mesh of more than one dimension" f()
    end
    # A mesh of two dimensions names the readers of its fields.
    sol2 = solve(problem)
    @test isempty(sol2.probes)
    @test_throws "probe and along a segment with line_profile" get_profile(sol2, :T, 1)
end
