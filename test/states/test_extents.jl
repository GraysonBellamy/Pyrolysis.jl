using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: cell_extents, cell_corners
using Pyrolysis.States
using Pyrolysis.Integration: setup

include(joinpath(@__DIR__, "..", "helpers", "lateral_law.jl"))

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
    # tolerance along an axis is `reltol` times the narrowest cell around it
    # along that axis, and each cell's multiplier tolerance `reltol` times its
    # least extent squared over the first step, neither with the mass
    # tolerance's `threshold`, under the potential closure and under the column
    # closure of a single column.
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
    potential = setup(
        problem(xs);
        use_ale = true,
        closure = :potential,
        slip = (:left => 1, :right => 1),
        reltol,
        threshold,
        time_scale = dt,
    )
    column = setup(
        problem(xs[1:2]);
        use_ale = true,
        closure = :column,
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
            @test tol[position_index(L, nd, 1)] ≈ reltol * 0.002 rtol = 1e-13
            @test tol[position_index(L, nd, 2)] ≈ reltol * hz rtol = 1e-13
        end
        for i = 1:n_cells(L)
            e = cp.def.setup.reference.thickness[i]
            @test tol[multiplier_index(L, i)] ≈ reltol * e^2 / dt rtol = 1e-13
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
    kw = (;
        use_ale = true,
        closure = :potential,
        slip = (:left => 1, :right => 1),
        energy_state = energy,
    )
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
    # each node's position tolerance along r and along z is `reltol` times the
    # narrowest cell around it along that axis, an axis node's included, and
    # each cell's multiplier tolerance `reltol` times its least extent squared
    # over the first step.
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
    potential = setup(
        problem(rs);
        use_ale = true,
        closure = :potential,
        slip = (:right => 1,),
        reltol,
        threshold,
        time_scale = dt,
    )
    column = setup(
        problem(rs[1:2]);
        use_ale = true,
        closure = :column,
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
            @test tol[position_index(L, nd, 1)] ≈ reltol * hr rtol = 1e-13
            @test tol[position_index(L, nd, 2)] ≈ reltol * hz rtol = 1e-13
        end
        for i = 1:n_cells(L)
            e = cp.def.setup.reference.thickness[i]
            @test tol[multiplier_index(L, i)] ≈ reltol * e^2 / dt rtol = 1e-13
        end
    end
end

@testset "the tolerances of a moving meridian section" begin
    _meridian_tolerances()
end

# The mean chords of a quadrilateral with corners `p` in tensor order, by
# hand: its area by the shoelace formula over its counter-clockwise corners,
# over half the sum of its sides' spans across each axis (|Δy| for x, |Δx|
# for y).
function _mean_chords(p)
    v = (p[1], p[2], p[4], p[3])
    edges = [v[mod1(k + 1, 4)] - v[k] for k = 1:4]
    area =
        sum(v[k][1] * v[mod1(k + 1, 4)][2] - v[mod1(k + 1, 4)][1] * v[k][2] for k = 1:4) / 2
    return SVector(
        area / (sum(e -> abs(e[2]), edges) / 2),
        area / (sum(e -> abs(e[1]), edges) / 2),
    )
end

@testset "the extents of a polar cell are its mean chords along x and y" begin
    r1, r2 = 0.004, 0.006
    # A cell of a sector from 30° to 60°, centred at 45°, corners r(cos θ, sin θ).
    # Its area, the trapezoid of its two chords, is (r₂² − r₁²) sin(30°)/2. Its
    # sides span across x (|Δy|) (r₂ − r₁)/2 and (r₂ − r₁)√3/2 along the rays
    # and r₁(√3 − 1)/2, r₂(√3 − 1)/2 along the chords, half their sum
    # (√3 r₂ − r₁)/2; the cell is its own mirror image in the line at 45°, so
    # its |Δx| sum the same. Both extents are (r₂² − r₁²)/(2(√3 r₂ − r₁)),
    # 1.564 mm: neither the radial length 2 mm nor the arc r̄Δθ = 2.618 mm.
    mesh = sector_mesh([r1, r2], [π / 6, π / 3])
    flat = reduce(vcat, mesh.positions)
    e = (r2^2 - r1^2) / (2 * (√3 * r2 - r1))
    @test cell_extents(cell_corners(flat, mesh.topology, 1)) ≈ SVector(e, e) rtol = 1e-14
    # The same cell centred at 0°, from −15° to 15°: its rays span
    # (r₂ − r₁) sin 15° across x each and its chords 2r sin 15°, half their sum
    # 2r₂ sin 15°; across y the rays span (r₂ − r₁) cos 15° each and the
    # chords, vertical, nothing, half the sum (r₂ − r₁) cos 15°.
    mesh = sector_mesh([r1, r2], [-π / 12, π / 12])
    flat = reduce(vcat, mesh.positions)
    area = (r2^2 - r1^2) / 4
    @test cell_extents(cell_corners(flat, mesh.topology, 1)) ≈
          SVector(area / (2r2 * sin(π / 12)), area / ((r2 - r1) * cos(π / 12))) rtol = 1e-14
end

function _annulus_tolerances()
    # A ring of 2 × 8 cells pinned on its inner circle: each node's position
    # tolerance along x and along y is `reltol` times the narrowest cell around
    # it along that axis, the cells' mean chords as on any planar cell, and
    # each cell's multiplier tolerance `reltol` times its least extent squared
    # over the first step.
    r, n_θ = [0.004, 0.005, 0.007], 8
    mesh = annulus_mesh(r, n_θ; pinned = (:inner,))
    topo = mesh.topology
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(
            name = :inert,
            components = (SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 0.3),),
        ),
        bc_set = BoundaryConditionSet(thermal = (outer = AdiabaticBC(),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    reltol, threshold, dt = 1e-6, 1e-2, 1e-3
    cp = setup(
        problem;
        use_ale = true,
        closure = :potential,
        reltol,
        threshold,
        time_scale = dt,
    )
    L = cp.def.layout
    tol = cp.abstol
    corners = [map(nd -> mesh.positions[nd], c.nodes) for c in topo.cells]
    chords = map(_mean_chords, corners)
    @test [cell_extents(p) for p in corners] ≈ chords rtol = 1e-13
    # A quarter turn maps each cell onto the cell two angles further on
    # (four cells on), swapping its extents along x and y.
    for i = 1:(n_cells(topo)-4)
        @test reverse(chords[i+4]) ≈ chords[i] rtol = 1e-13
    end
    @test cp.def.setup.reference.thickness ≈ minimum.(chords) rtol = 1e-13
    h = fill(Inf, 2, n_nodes(topo))
    for (i, c) in enumerate(topo.cells), nd in c.nodes, k = 1:2
        h[k, nd] = min(h[k, nd], chords[i][k])
    end
    for nd = 1:n_nodes(topo), k = 1:2
        @test tol[position_index(L, nd, k)] ≈ reltol * h[k, nd] rtol = 1e-13
    end
    for i = 1:n_cells(L)
        @test tol[multiplier_index(L, i)] ≈ reltol * minimum(chords[i])^2 / dt rtol = 1e-13
    end
end

@testset "the tolerances of a moving annulus follow its cells' planar extents" begin
    _annulus_tolerances()
end

# Under a lateral shrinkage law of a mesh of dimension `D`, the tolerance of the area
# is `reltol` times the measure at the start, and that of the lateral rate the smallest
# tolerance of a node's velocity over `extent`, the initial length the rate stretches.
# A node's velocity tolerance along an axis is `reltol · threshold · h` over the first
# step, `h` its narrowest cell along that axis, with the mass tolerance's `threshold`
# although the positions of a mesh a closure moves are held without it.
function _lateral_tolerances(problem, extent)
    reltol, threshold, dt = 1e-6, 1e-2, 1e-3
    cp = setup(problem; use_ale = true, reltol, threshold, time_scale = dt)
    L, topo = cp.def.layout, problem.mesh.topology
    flat = reduce(vcat, problem.mesh.positions)
    h = fill(Inf, dimension(L), n_nodes(topo))
    for i = 1:n_cells(topo)
        e = cell_extents(cell_corners(flat, topo, i))
        for nd in topo.cells[i].nodes, k = 1:dimension(L)
            h[k, nd] = min(h[k, nd], e[k])
        end
    end
    slowest = minimum(
        reltol * threshold * h[k, nd] / dt for (k, nd) in Tuple.(CartesianIndices(h))
    )
    @test cp.abstol[lateral_rate_index(L)] == slowest / extent
    @test cp.abstol[area_index(L)] == reltol * topo.cross_section
end

@testset "the lateral rate's tolerance on a section under a lateral shrinkage law" begin
    # A section 2 cm wide and 1 cm high, its cells unequal along both axes. A planar
    # section takes its whole lateral extent wherever the plane it shrinks towards
    # lies: its middle, or a symmetry plane at its edge.
    x = 0.02 .* [0.0, 0.2, 0.5, 0.7, 1.0]
    z = lateral_heights(8)
    width, height = x[end] - x[1], z[end] - z[1]
    _lateral_tolerances(lateral_section(box_mesh(x, z)), width)
    _lateral_tolerances(lateral_section(box_mesh(x, z); symmetry = (:left,)), width)
    _lateral_tolerances(lateral_section(box_mesh(x, z; cross_section = 0.05)), width)
    # With the columns along the first axis the lateral extent is the height.
    _lateral_tolerances(lateral_section(box_mesh(x, z; columns = 1)), height)
    # A meridian section shrinks towards its axis: its largest radius, on a section
    # that reaches the axis and on one that does not.
    tube = TUBE_INNER_RADIUS .+ x
    for r in (x, tube)
        section = lateral_section(box_mesh(r, z; coordinates = Cylindrical()))
        _lateral_tolerances(section, r[end])
    end
    # A line's rate stretches its thickness.
    _lateral_tolerances(lateral_line(z), height)
end
