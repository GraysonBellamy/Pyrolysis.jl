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
        (
            "moving between slip walls",
            (; use_ale = true, closure = :potential, slip = _SLIP),
        ),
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
    ("moving between slip walls", (; use_ale = true, closure = :potential, slip = _SLIP)),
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

@testset "the pore state at points, along a segment and at a level: the snapshot's, $(energy) form" for energy in
                                                                                                        (
    :temperature,
    :enthalpy,
)
    sol = solve(_example(); energy_state = energy)
    @test sol.retcode === :Success
    topo = _example().mesh.topology
    centres = snapshot(sol, 1).cell_centers
    for k in eachindex(sol.t)
        s = snapshot(sol, k)
        # At a cell centre, without interpolation, a probe is the cell's value.
        for i in eachindex(centres)
            point = Tuple(centres[i])
            @test probe(sol, :P, point; snapshot = k) == s.P[i]
            @test probe(sol, :φ, point; snapshot = k) == s.φ[i]
            @test probe(sol, :p3, point; snapshot = k) == s.p[3, i]
            @test probe(sol, :p1, point; snapshot = k) == 0
            @test probe(sol, :p, point; snapshot = k) == s.p[:, i]
        end
    end
    k = length(sol.t)
    s = snapshot(sol, k)
    lp = line_profile(sol, :P, (0.0, 0.0052), (0.02, 0.0052); n = 9, snapshot = k)
    x0 = reinterpret(Float64, _example().mesh.positions)
    cells = [only(locate_probes(topo, x0, (q = p,))).cell for p in lp.points]
    @test lp.values == s.P[cells]
    @test size(
        line_profile(sol, :p, (0.0, 0.0052), (0.02, 0.0052); n = 9, snapshot = k).values,
    ) == (3, 9)
    # The heated top holds the gas it makes: a level between the extrema is
    # crossed.
    level = (minimum(s.P) + maximum(s.P)) / 2
    @test minimum(s.P) < level < maximum(s.P)
    @test !isempty(contour(sol, :P, level; snapshot = k))
    @test !isempty(contour(sol, :p3, level; snapshot = k))
    point = Tuple(centres[1])
    @test_throws "use :T, :ξ, :ξj, :m, :mj, :P, :φ, :p or :pj" probe(
        sol,
        :q,
        point;
        snapshot = k,
    )
    @test_throws "names component 4 of 3" probe(sol, :p4, point; snapshot = k)
    @test_throws "contour reads a scalar field (:T, :ξj, :mj, :P, :φ or :pj), not :p" contour(
        sol,
        :p,
        level;
        snapshot = k,
    )
    # A material without gas: NaN.
    inert = solve(
        _inert_on(box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 5))),
    )
    @test isnan(probe(inert, :P, (0.01, 0.005); snapshot = 2))
    @test isnan(probe(inert, :φ, (0.01, 0.005); snapshot = 2))
    @test all(isnan, probe(inert, :p, (0.01, 0.005); snapshot = 2))
end

@testset "the distribution of a tag against its series, $(name), $(energy) form" for (
        name,
        kw,
    ) in (
        ("fixed", (;)),
        (
            "moving between slip walls",
            (; use_ale = true, closure = :potential, slip = _SLIP),
        ),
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

# A solid cylinder 1 cm in radius and 1 cm high of the inert solid, its
# meridian section of 3 × 4 cells from the axis (the rings unequal) revolved
# over the full turn, heated on its outer radius and on top, its bottom
# adiabatic, saved at four times.
const _RZ_R = [0.0, 0.004, 0.007, 0.01]
const _RZ_Z = collect(range(0.0, 0.01; length = 5))
const _RZ_Q_SIDE, _RZ_Q_TOP = 1.5e4, 3e4
_rz_heated() = PyrolysisProblem(
    mesh = box_mesh(_RZ_R, _RZ_Z; coordinates = Cylindrical()),
    material = _inert(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = HeatFluxBC(_RZ_Q_TOP),
            right = HeatFluxBC(_RZ_Q_SIDE),
            bottom = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0 + 1e4 * x[2] + 5e3 * x[1],
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 2.0),
    output_times = [0.0, 0.5, 1.0, 2.0],
)

# The section's cell of ring `I` and row `J`, numbered with `r` fastest as
# `box_mesh` numbers them, and back.
_rz_index(I, J) = I + (J - 1) * (length(_RZ_R) - 1)
_rz_ring_row(i) = (mod1(i, length(_RZ_R) - 1), cld(i, length(_RZ_R) - 1))

# The cell that holds the point `p` of the section, off its interior node
# lines.
_rz_cell(p) = _rz_index(
    min(searchsortedlast(_RZ_R, p[1]), length(_RZ_R) - 1),
    min(searchsortedlast(_RZ_Z, p[2]), length(_RZ_Z) - 1),
)

# The centroid of cell `i`'s rectangle in `(r, z)`.
function _rz_centroid(i)
    I, J = _rz_ring_row(i)
    return SVector((_RZ_R[I] + _RZ_R[I+1]) / 2, (_RZ_Z[J] + _RZ_Z[J+1]) / 2)
end

# The least-squares gradient of the cell values `T` in cell `i`, written out:
# the differences to its face neighbours' centroids in `(r, z)`, each weighted
# by the inverse square of its distance, with no image across the axis.
function _rz_gradient(T, i)
    I, J = _rz_ring_row(i)
    M, b = zero(SMatrix{2,2,Float64}), zero(SVector{2,Float64})
    for (I2, J2) in ((I - 1, J), (I + 1, J), (I, J - 1), (I, J + 1))
        (1 <= I2 < length(_RZ_R) && 1 <= J2 < length(_RZ_Z)) || continue
        j = _rz_index(I2, J2)
        d = _rz_centroid(j) - _rz_centroid(i)
        M += d * d' / dot(d, d)
        b += (T[j] - T[i]) * d / dot(d, d)
    end
    return M \ b
end

# The cell values `T` interpolated in cell `i` to the point `p`: the cell's
# value plus its gradient times the offset from its centroid.
_rz_interpolated(T, i, p) =
    T[i] + dot(_rz_gradient(T, i), SVector{2,Float64}(p...) - _rz_centroid(i))

# The node values of `T` (by ring and row of the nodes): per node, the mean
# over the cells around it of each cell's interpolation to the node.
function _rz_node_values(T)
    nr, nz = length(_RZ_R) - 1, length(_RZ_Z) - 1
    V = zeros(nr + 1, nz + 1)
    for I = 1:(nr+1), J = 1:(nz+1)
        x = SVector(_RZ_R[I], _RZ_Z[J])
        around = [
            _rz_index(I2, J2) for
            I2 in (I - 1, I), J2 in (J - 1, J) if 1 <= I2 <= nr && 1 <= J2 <= nz
        ]
        V[I, J] = sum(_rz_interpolated(T, i, x) for i in around) / length(around)
    end
    return V
end

# The node values `V` taken linearly along the edge of the section's mesh
# that holds `p`: a ring's radius where `p` lies on one, else a row's
# height; `nothing` where `p` lies on no edge.
function _rz_on_edge(V, p)
    if p[1] in _RZ_R
        I = findfirst(==(p[1]), _RZ_R)
        J = min(searchsortedlast(_RZ_Z, p[2]), length(_RZ_Z) - 1)
        s = (p[2] - _RZ_Z[J]) / (_RZ_Z[J+1] - _RZ_Z[J])
        return V[I, J] + s * (V[I, J+1] - V[I, J])
    elseif p[2] in _RZ_Z
        J = findfirst(==(p[2]), _RZ_Z)
        I = min(searchsortedlast(_RZ_R, p[1]), length(_RZ_R) - 1)
        s = (p[1] - _RZ_R[I]) / (_RZ_R[I+1] - _RZ_R[I])
        return V[I, J] + s * (V[I+1, J] - V[I, J])
    end
    return nothing
end

# Probes and profiles of the heated cylinder at points `(r, z)` of its
# section: the value is the cell's, with `interpolate` the cell's
# least-squares interpolation in `(r, z)`; the axis is a line of the section
# like any other, and a point off the section is refused. The cells' centres
# are their rectangles' centroids, not weighted by the radius, and their
# masses those of their rings over the full turn.
function _meridian_points(energy)
    sol = solve(_rz_heated(); energy_state = energy)
    @test sol.retcode === :Success
    @test snapshot_times(sol) == sol.t
    k = length(sol.t)
    s = snapshot(sol, k)
    for i in eachindex(s.cell_centers)
        I, J = _rz_ring_row(i)
        @test s.cell_centers[i] ≈ _rz_centroid(i) rtol = 1e-14
        ring = 2π * (_RZ_R[I+1]^2 - _RZ_R[I]^2) / 2 * (_RZ_Z[J+1] - _RZ_Z[J])
        @test s.m[1, i] ≈ s.ξ[1, i] * ring rtol = 1e-13
    end
    # Inside a cell, on the axis, and in a cell on the axis.
    for p in ((0.0055, 0.0061), (0.0, 0.0061), (0.0013, 0.0021))
        i = _rz_cell(p)
        @test probe(sol, :T, p; snapshot = k) == s.T[i]
        @test probe(sol, :m1, p; snapshot = k) == s.m[1, i]
        v = probe(sol, :T, p; snapshot = k, interpolate = true)
        @test abs(v - _rz_interpolated(s.T, i, p)) <= 1e-12 * v
    end
    # A negative radius, beyond the outer radius, above the top.
    for p in ((-1e-4, 0.005), (0.0101, 0.005), (0.005, 0.0101))
        @test_throws "lies in no cell of the mesh" probe(sol, :T, p; snapshot = k)
    end
    # Along a radius from the axis: the points `(r, z)`, their distance the
    # radius, their values those of the cells of the row.
    radius = line_profile(sol, :T, (0.0, 0.0061), (0.01, 0.0061); n = 9, snapshot = k)
    @test all(p -> p[2] == 0.0061, radius.points)
    @test [p[1] for p in radius.points] ≈ range(0.0, 0.01; length = 9) rtol = 1e-15
    @test radius.distance ≈ range(0.0, 0.01; length = 9) rtol = 1e-15
    @test radius.values == s.T[_rz_cell.(radius.points)]
    @test unique(_rz_cell.(radius.points)) == [_rz_index(I, 3) for I = 1:3]
    # Along the axis: the cells of the axis column.
    axis = line_profile(sol, :T, (0.0, 0.0), (0.0, 0.01); n = 6, snapshot = k)
    @test all(p -> p[1] == 0.0, axis.points)
    @test _rz_cell.(axis.points) == _rz_index.(1, [1, 1, 2, 3, 4, 4])
    @test axis.values == s.T[_rz_cell.(axis.points)]
    # Along `z` inside the section, interpolated.
    column = line_profile(
        sol,
        :T,
        (0.0055, 0.0),
        (0.0055, 0.01);
        n = 6,
        snapshot = k,
        interpolate = true,
    )
    @test all(p -> p[1] == 0.0055, column.points)
    for (p, v) in zip(column.points, column.values)
        @test abs(v - _rz_interpolated(s.T, _rz_cell(p), p)) <= 1e-12 * v
    end
end

@testset "probes and profiles on a meridian section, in (r, z): $(energy) form" for energy in
                                                                                    (
    :temperature,
    :enthalpy,
)
    _meridian_points(energy)
end

# A field linear in `(r, z)` written into the last snapshot: the fits in the
# cells on the axis take no image across it, so the interpolation is exact
# there as everywhere, and each contour is the straight level line from one
# side of the section to another, the axis included.
function _meridian_linear()
    sol = solve(_rz_heated())
    k = length(sol.t)
    a, b = 600.0, SVector(1.2e4, -3.4e4)
    _linear_T!(sol, k, a, b)
    exact(p) = a + dot(b, SVector{2,Float64}(p...))
    for p in (
        (0.0, 0.0),
        (0.0, 0.0061),
        (0.0013, 0.0021),
        (0.0055, 0.0061),
        (0.0099, 0.0001),
        (0.01, 0.01),
    )
        v = probe(sol, :T, p; snapshot = k, interpolate = true)
        @test abs(v - exact(p)) <= 1e-12 * exact(p)
    end
    lp = line_profile(
        sol,
        :T,
        (0.0, 0.0061),
        (0.01, 0.0061);
        n = 9,
        snapshot = k,
        interpolate = true,
    )
    @test all(((p, v),) -> abs(v - exact(p)) <= 1e-12 * exact(p), zip(lp.points, lp.values))
    near(p, q) = maximum(abs, p - q) <= 1e-12 * 0.01
    for level in (350.0, 500.0, 650.0)
        lines = contour(sol, :T, level; snapshot = k)
        @test length(lines) == 1
        line = only(lines)
        @test all(p -> abs(exact(p) - level) <= 1e-12 * level, line)
        ends = _ends(a, b, level, 0.01, 0.01)
        @test length(ends) == 2
        @test (near(line[1], ends[1]) && near(line[end], ends[2])) ||
              (near(line[1], ends[2]) && near(line[end], ends[1]))
    end
end

@testset "a field linear in (r, z) on a meridian section: exact on the axis" begin
    _meridian_linear()
end

# The contours of the heated cylinder's temperature: polylines in `(r, z)`
# inside the section, each point on an edge of its mesh where the node
# values (the cells' interpolations to the node, averaged), linear along the
# edge, equal the level; an open polyline ends on the section's outline.
function _meridian_contours(energy)
    sol = solve(_rz_heated(); energy_state = energy)
    k = length(sol.t)
    s = snapshot(sol, k)
    V = _rz_node_values(s.T)
    R, H = _RZ_R[end], _RZ_Z[end]
    lo, hi = extrema(s.T)
    for level in lo .+ (0.2, 0.5, 0.8) .* (hi - lo)
        lines = contour(sol, :T, level; snapshot = k)
        @test !isempty(lines)
        for line in lines
            @test all(p -> 0 <= p[1] <= R && 0 <= p[2] <= H, line)
            on_edge = [_rz_on_edge(V, p) for p in line]
            @test all(!isnothing, on_edge)
            @test all(v -> abs(v - level) <= 1e-12 * level, filter(!isnothing, on_edge))
            line[1] == line[end] && continue
            @test all(p -> p[1] == 0 || p[1] == R || p[2] == 0 || p[2] == H, line[[1, end]])
        end
    end
end

@testset "contours on a meridian section, in (r, z): $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    _meridian_contours(energy)
end

# The distributions of the heated cylinder's tags: the axis's faces have no
# area and, under no flux, the temperature through which their cells conduct
# nothing, the cells' own to round-off (the cross part at an axis face is
# round-off), their plain mean the axis's series; a side's face is the surface its edge sweeps over the wedge
# `Θ`, of area `Θ r̄ L`: `Θ R Δz` on the outer radius, `Θ (r₁ + r₂)/2 |r₂ − r₁|`
# on the top; their area-weighted means are the tags' series.
function _meridian_distributions(energy)
    sol = solve(_rz_heated(); energy_state = energy)
    Θ, R, H = 2π, _RZ_R[end], _RZ_Z[end]
    nr, nz = length(_RZ_R) - 1, length(_RZ_Z) - 1
    for k in (1, length(sol.t))
        s = snapshot(sol, k)
        axis = boundary_distribution(sol, :axis; snapshot = k)
        @test axis.t == sol.t[k]
        rows = [searchsortedlast(_RZ_Z, c[2]) for c in axis.center]
        @test sort(rows) == 1:nz
        @test axis.center == [SVector(0.0, (_RZ_Z[J] + _RZ_Z[J+1]) / 2) for J in rows]
        @test all(==(0.0), axis.area)
        @test axis.T ≈ s.T[_rz_index.(1, rows)] rtol = 1e-14
        @test all(iszero, axis.heat_flux)
        @test all(iszero, axis.mass_flux)
        @test sol.boundary_area[:axis][k] == 0.0
        @test sum(axis.T) / nz ≈ sol.boundary_T[:axis][k] rtol = 1e-14
        @test sol.boundary_position[:axis].mean[k] === -0.0

        right = boundary_distribution(sol, :right; snapshot = k)
        rows = [searchsortedlast(_RZ_Z, c[2]) for c in right.center]
        @test sort(rows) == 1:nz
        @test all(c -> c[1] == R, right.center)
        for (J, area) in zip(rows, right.area)
            @test area ≈ Θ * R * (_RZ_Z[J+1] - _RZ_Z[J]) rtol = 1e-14
        end
        A = sum(right.area)
        @test A ≈ sol.boundary_area[:right][k] rtol = 1e-14
        @test A ≈ Θ * R * H rtol = 1e-14
        @test right.heat_flux == fill(_RZ_Q_SIDE, nz)
        @test sum(right.T .* right.area) / A ≈ sol.boundary_T[:right][k] rtol = 1e-12
        @test sum(right.heat_flux .* right.area) / A ≈ sol.boundary_heat_flux[:right].net[k] rtol =
            1e-12
        @test sol.boundary_position[:right].mean[k] ≈ R rtol = 1e-14

        top = boundary_distribution(sol, :top; snapshot = k)
        rings = [searchsortedlast(_RZ_R, c[1]) for c in top.center]
        @test sort(rings) == 1:nr
        @test all(c -> c[2] == H, top.center)
        for (I, area) in zip(rings, top.area)
            r₁, r₂ = _RZ_R[I], _RZ_R[I+1]
            @test area ≈ Θ * (r₁ + r₂) / 2 * abs(r₂ - r₁) rtol = 1e-14
        end
        A = sum(top.area)
        @test A ≈ sol.boundary_area[:top][k] rtol = 1e-14
        @test A ≈ Θ * R^2 / 2 rtol = 1e-14
        @test top.heat_flux == fill(_RZ_Q_TOP, nr)
        @test sum(top.T .* top.area) / A ≈ sol.boundary_T[:top][k] rtol = 1e-12
        @test sol.boundary_position[:top].mean[k] ≈ H rtol = 1e-14
    end
end

@testset "the distributions of a meridian section's tags: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    _meridian_distributions(energy)
end
