# The per-tag series of a solution: the live area of each tag, its heat-flux
# decomposition, its outflow and the position of its faces along its mean
# outward normal; the surface's extras as means over its faces; the tags
# whose outflow counts as the mass loss.

using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes

const _R, _P = 8.314462618, 101325.0

# A hydrate dried from the top: steam and nitrogen leave through the open
# faces, the top always, the bottom where `open_bottom`.
function _hydrate(; open_bottom)
    material = Material(
        name = :hydrate,
        components = (
            SolidComponent(
                :hydrate,
                ρ = 500.0,
                ρ_intrinsic = 2300.0,
                λ = 1e-7,
                c = 1000.0,
                k = 0.3,
                κ = 1e-14,
            ),
            SolidComponent(
                :dry,
                ρ = 425.0,
                ρ_intrinsic = 2600.0,
                λ = 1e-7,
                c = 800.0,
                k = 0.1,
                κ = 1e-13,
            ),
            GaseousComponent(:steam, M = 0.018, c = 2000.0, k = 0.025),
            GaseousComponent(:N2, M = 0.028, c = 1040.0, k = 0.026),
        ),
        reactions = (
            Reaction(
                :dehydrate,
                :hydrate => (:dry, :steam);
                A = 6.17e9,
                E = 9.08e4,
                h = 5.7e5,
                yields = (0.85, 0.15),
            ),
        ),
    )
    φ = 1 - 500.0 / 2300.0
    n2 = _P * 0.028 * φ / (_R * 450.0)
    ambient = AmbientGasBC(GasReservoir(P = _P, T = 300.0, mole_fractions = (N2 = 1.0,)))
    heated =
        RadiativeFluxBC(2e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)
    return PyrolysisProblem(
        mesh = uniform_mesh(0.01, 12),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = heated, bottom = ConvectiveBC(h = 10.0, T_inf = 300.0)),
            mass = (top = ambient, bottom = open_bottom ? ambient : ImpermeableBC()),
        ),
        T_initial = z -> 400.0 + 5000.0 * z,
        ξ_initial = [z -> 500.0, z -> 0.0, z -> 0.0, z -> n2],
        tspan = (0.0, 20.0),
        output_times = collect(0.0:5.0:20.0),
    )
end

@testset "a line: each tag's series in closed form, the surface's equal to its tag's" begin
    sol = solve(_hydrate(open_bottom = true))
    @test succeeded(sol)
    x = sol.extras
    nt = length(sol.t)
    for tag in (:top, :bottom)
        @test sol.boundary_area[tag] == ones(nt)
        @test sol.boundary_outflow[tag] ==
              sol.boundary_mass_flux[tag] .* sol.boundary_area[tag]
    end
    # Gas crosses both faces, and the ledger's outflow is their sum.
    @test all(>(0), sol.boundary_outflow[:top][2:end])
    @test any(!iszero, sol.boundary_outflow[:bottom])
    @test sol.boundary_outflow[:top] .+ sol.boundary_outflow[:bottom] ≈ x.mass_outflow rtol =
        1e-12
    @test sol.mass_loss_rate ≈ sol.boundary_outflow[:top] .+ sol.boundary_outflow[:bottom] rtol =
        1e-14
    q = sol.boundary_heat_flux[:top]
    @test q.net == x.surface_heat_flux_net
    @test q.absorbed == x.surface_heat_flux_absorbed
    @test q.reradiation == x.surface_heat_flux_reradiation
    @test q.convection == x.surface_heat_flux_convection
    @test q.conduction == x.surface_heat_flux_conduction
    @test sol.boundary_heat_flux[:bottom].net == x.back_heat_flux
    @test all(>(0), q.absorbed)
    @test all(<(0), sol.boundary_heat_flux[:bottom].net[2:end])
    # A fixed line: the top at its height, the back at the origin, signed.
    for p in (sol.boundary_position[:top], sol.boundary_position[:bottom])
        @test p.mean == p.min == p.max
    end
    @test all(==(0.01), sol.boundary_position[:top].mean)
    @test all(x -> x === -0.0, sol.boundary_position[:bottom].mean)
    @test x.min_cell_thickness ≈ fill(0.01 / 12, nt) rtol = 1e-12
end

@testset "the outflow that counts as the mass loss: the tags `outflow` names" begin
    problem = _hydrate(open_bottom = true)
    every = solve(problem)
    top = solve(problem; outflow = :top)
    both = solve(problem; outflow = (:bottom, :top))
    # The solve is the same; only the numerator of the mass loss changes.
    @test top.t == every.t && top.raw_solution.u == every.raw_solution.u
    @test top.boundary_outflow == every.boundary_outflow
    @test top.mass_loss_rate == top.boundary_outflow[:top] ./ top.boundary_area[:top]
    @test top.extras.MLR_gauge == top.boundary_outflow[:top] ./ 1.0
    @test top.mass_loss_rate != every.mass_loss_rate
    @test both.mass_loss_rate == every.mass_loss_rate
    @test both.extras.MLR_gauge == every.extras.MLR_gauge
    @test top.extras.mass_outflow == every.extras.mass_outflow
    @test_throws ArgumentError solve(problem; outflow = :side)
    @test_throws ArgumentError solve(problem; outflow = (:top, :side))
end

@testset "a radial line whose surface is the face on the axis: plain means of no area" begin
    slab = Material(
        name = :slab,
        components = (SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 0.5),),
        reactions = (),
    )
    problem = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 12; coordinates = Cylindrical()),
        material = slab,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(2e4) + RadiativeBC(T_inf = 300.0),
                bottom = AdiabaticBC(),
            ),
        ),
        T_initial = z -> 300.0 + 1e4 * z,
        ξ_initial = [z -> 1000.0],
        tspan = (0.0, 10.0),
    )
    sol = solve(problem; surface = :bottom, back = :top)
    x = sol.extras
    @test all(iszero, sol.boundary_area[:bottom])
    @test all(>(0), sol.boundary_area[:top])
    # The face's own values: its cell's conductivity, the adiabatic condition.
    @test x.surface_conductivity ≈ fill(0.5, length(sol.t)) rtol = 1e-12
    @test all(isfinite, x.surface_emissivity)
    @test all(iszero, x.surface_heat_flux_net)
    @test x.surface_heat_flux_conduction == sol.boundary_heat_flux[:bottom].conduction
    @test all(p -> p === -0.0, sol.boundary_position[:bottom].mean)
    @test all(isfinite, sol.surface_T)
end

# A 2 cm × 1 cm box of 4 × 8 cells per metre of depth whose char-forming
# solid keeps its gas, heated on `:top` and on `:left` by fluxes that vary
# along the faces, absorbed whole; the other sides adiabatic.
_q_top(x) = 5e4 * (1 - 0.3 * abs(x[1] - 0.01) / 0.01)
_q_left(x) = 2e4 * (1 + 0.5 * x[2] / 0.01)
function _mapped(; moving = false)
    wood = Material(
        name = :wood,
        components = (
            SolidComponent(
                :wood,
                ρ_intrinsic = 1500.0,
                λ = 0.0,
                ρ = 500.0,
                c = 1500.0,
                k = 0.15,
                ε = 0.9,
            ),
            SolidComponent(
                :char,
                ρ_intrinsic = 1800.0,
                λ = 0.0,
                ρ = 150.0,
                c = 1100.0,
                k = 0.08,
                ε = 0.95,
            ),
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
        ),
        reactions = (
            Reaction(
                :pyrolysis,
                1 => (2, 3);
                A = 1e10,
                E = 1.5e5,
                h = -3e5,
                yields = (0.25, 0.75),
            ),
        ),
    )
    return PyrolysisProblem(
        mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 9)),
        material = wood,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(AtFace((x, t) -> _q_top(x)); absorptivity = 1.0) +
                      RadiativeBC(T_inf = 300.0),
                left = RadiativeFluxBC(AtFace((x, t) -> _q_left(x)); absorptivity = 1.0),
                bottom = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
        ),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 2.0),
        output_times = collect(0.0:0.5:2.0),
    )
end

@testset "a fixed box: the absorbed flux of two heated tags against their maps" begin
    sol = solve(_mapped())
    @test succeeded(sol)
    nt = length(sol.t)
    top = [SVector(x, 0.01) for x = 0.0025:0.005:0.0175]
    left = [SVector(0.0, z) for z = 0.000625:0.00125:0.009375]
    @test sol.boundary_area[:top] ≈ fill(0.02, nt) rtol = 1e-14
    @test sol.boundary_area[:left] ≈ fill(0.01, nt) rtol = 1e-14
    exact_top = sum(_q_top(x) * 0.005 for x in top)
    exact_left = sum(_q_left(x) * 0.00125 for x in left)
    absorbed(tag) = sol.boundary_heat_flux[tag].absorbed .* sol.boundary_area[tag]
    @test maximum(abs, absorbed(:top) .- exact_top) <= 1e-13 * exact_top
    @test maximum(abs, absorbed(:left) .- exact_left) <= 1e-13 * exact_left
    @test all(iszero, sol.boundary_heat_flux[:right].net)
    # The surface's series are its tag's.
    @test sol.extras.surface_heat_flux_absorbed == sol.boundary_heat_flux[:top].absorbed
    @test sol.surface_T == sol.boundary_T[:top]
    # Each tag's faces lie on one line, at their coordinate along the normal.
    for (tag, at) in ((:top, 0.01), (:bottom, 0.0), (:left, 0.0), (:right, 0.02))
        p = sol.boundary_position[tag]
        @test all(≈(at; atol = 1e-16), p.mean)
        @test p.min == p.max == p.mean
    end
    # The thinnest cell's extent: the cell height.
    @test sol.extras.min_cell_thickness ≈ fill(0.00125, nt) rtol = 1e-12
    # The gas a reaction produces stays in its cell: nothing leaves.
    @test all(iszero, sol.mass_loss_rate)
    for tag in (:top, :bottom, :left, :right)
        @test all(iszero, sol.boundary_outflow[tag])
    end
    @test any(>(0), sol.extras.gas_generation_rate)
end

@testset "a tag whose faces close on themselves has no position" begin
    x = collect(range(0.0, 0.01; length = 4))
    ids = LinearIndices((4, 4))
    positions = [SVector(x[i], x[j]) for j = 1:4 for i = 1:4]
    cells = [(ids[i, j], ids[i+1, j], ids[i, j+1], ids[i+1, j+1]) for j = 1:3 for i = 1:3]
    mesh = cell_mesh(positions, cells; tag = (i, k, s) -> :wall)
    solid = Material(
        name = :solid,
        components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        reactions = (),
    )
    sol = solve(
        PyrolysisProblem(
            mesh = mesh,
            material = solid,
            bc_set = BoundaryConditionSet(thermal = (wall = HeatFluxBC(1e3),)),
            T_initial = x -> 300.0,
            ξ_initial = [x -> 800.0],
            tspan = (0.0, 10.0),
        );
        surface = :wall,
    )
    @test succeeded(sol)
    @test sol.boundary_area[:wall] ≈ fill(0.04, length(sol.t)) rtol = 1e-14
    @test sol.boundary_heat_flux[:wall].net ≈ fill(1e3, length(sol.t)) rtol = 1e-12
    p = sol.boundary_position[:wall]
    @test all(isnan, p.mean) && all(isnan, p.min) && all(isnan, p.max)
end

@testset "a prescribed mesh velocity carries mass through the moving faces" begin
    solid = Material(
        name = :solid,
        components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        reactions = (),
    )
    # The mesh slides up over the solid at rest: the solid enters through the
    # top and leaves through the bottom, relative to the mesh.
    w = 1e-4
    rise(x, t) = SVector(0.0, w)
    problem = PyrolysisProblem(
        mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 9)),
        material = solid,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = HeatFluxBC(2e4),
                bottom = AdiabaticBC(),
                left = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
        ),
        T_initial = x -> 600.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 0.5),
        output_times = collect(0.0:0.1:0.5),
    )
    sol = solve(problem; use_ale = true, correction = PrescribedCorrection(rise))
    @test succeeded(sol)
    nt = length(sol.t)
    @test sol.boundary_outflow[:top] ≈ fill(-800.0 * w * 0.02, nt) rtol = 1e-10
    @test sol.boundary_outflow[:bottom] ≈ fill(800.0 * w * 0.02, nt) rtol = 1e-10
    @test all(iszero, sol.boundary_outflow[:left])
    total = sum(sol.boundary_outflow[tag] for tag in (:top, :bottom, :left, :right))
    gross = maximum(abs, sol.boundary_outflow[:top])
    @test maximum(abs, total .- sol.extras.mass_outflow) <= 1e-12 * gross
    @test maximum(abs, sol.mass_loss_rate .* sol.boundary_area[:top] .- total) <=
          1e-12 * gross
    # The top rises with the mesh, flat.
    p = sol.boundary_position[:top]
    @test p.mean ≈ 0.01 .+ w .* sol.t rtol = 1e-10
    @test p.max .- p.min ≈ zeros(nt) atol = 1e-15
end

@testset "areas and outflow are those of the mesh's depth" begin
    solid = Material(
        name = :solid,
        components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        reactions = (),
    )
    w = 1e-4
    rise(x, t) = SVector(0.0, w)
    problem(depth) = PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 0.02; length = 5),
            range(0.0, 0.01; length = 9);
            cross_section = depth,
        ),
        material = solid,
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
        T_initial = x -> 600.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 0.5),
        output_times = collect(0.0:0.1:0.5),
    )
    one, half = map((1.0, 0.5)) do depth
        solve(problem(depth); use_ale = true, correction = PrescribedCorrection(rise))
    end
    @test succeeded(one) && succeeded(half)
    nt = length(half.t)
    @test half.boundary_area[:top] ≈ fill(0.5 * 0.02, nt) rtol = 1e-14
    @test half.boundary_area[:left] ≈ fill(0.5 * 0.01, nt) rtol = 1e-14
    @test half.boundary_outflow[:top] ≈ fill(-800.0 * w * 0.02 * 0.5, nt) rtol = 1e-10
    @test half.boundary_outflow[:bottom] ≈ fill(800.0 * w * 0.02 * 0.5, nt) rtol = 1e-10
    for tag in (:top, :bottom, :left, :right)
        @test half.boundary_area[tag] ≈ 0.5 .* one.boundary_area[tag] rtol = 1e-12
        @test half.boundary_outflow[tag] ≈ 0.5 .* one.boundary_outflow[tag] rtol = 1e-12 atol =
            1e-20
        @test half.boundary_heat_flux[tag].net ≈ one.boundary_heat_flux[tag].net rtol =
            1e-12 atol = 1e-12
    end
    # Per-area series do not depend on the depth; totals do. The net outflow
    # is zero but for rounding (what enters the top leaves the bottom), so it
    # is held against the gross flux.
    gross = 800.0 * w
    @test maximum(abs, half.mass_loss_rate .- one.mass_loss_rate) <= 1e-12 * gross
    @test maximum(abs, half.extras.mass_outflow .- 0.5 .* one.extras.mass_outflow) <=
          1e-12 * gross * 0.5 * 0.02
    @test half.extras.live_mass ≈ 0.5 .* one.extras.live_mass rtol = 1e-12
    @test half.extras.cross_section_area_history == fill(0.5, nt)
end

# A solid cylinder 1 cm in radius and 1 cm high of an inert solid, its
# meridian section of 3 × 4 cells (the rings unequal) revolved over the wedge
# `Θ`, heated on top, convective on the side, its bottom adiabatic.
const _R_CYL, _H_CYL = 0.01, 0.01
_cylinder(Θ) = PyrolysisProblem(
    mesh = box_mesh(
        [0.0, 0.004, 0.007, _R_CYL],
        collect(range(0.0, _H_CYL; length = 5));
        coordinates = Cylindrical(),
        cross_section = Θ,
    ),
    material = Material(
        name = :solid,
        components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        reactions = (),
    ),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(2e4) + RadiativeBC(T_inf = 300.0),
            right = ConvectiveBC(h = 20.0, T_inf = 300.0),
        ),
    ),
    T_initial = x -> 300.0 + 1e4 * x[2] + 5e3 * x[1],
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 2.0),
    output_times = collect(0.0:0.5:2.0),
)

# The axis's faces have no area, so its temperature is the plain mean of its
# faces', each its cell's; a side's area is `Θ r̄ L` summed over its faces,
# which telescopes to `Θ R H` on the side and `Θ R²/2` on each end.
function _meridian_series(energy)
    topo = _cylinder(2π).mesh.topology
    on_axis = [topo.faces[f].cells[1] for f in axis_faces(topo)]
    @test length(on_axis) == 4
    for Θ in (2π, 1.0)
        sol = solve(_cylinder(Θ); energy_state = energy, back = :axis)
        @test succeeded(sol)
        @test sol.back === :axis
        @test snapshot_times(sol) == sol.t
        nt = length(sol.t)
        @test sol.boundary_area[:axis] == zeros(nt)
        @test sol.boundary_area[:right] ≈ fill(Θ * _R_CYL * _H_CYL, nt) rtol = 1e-14
        @test sol.boundary_area[:top] ≈ fill(Θ * _R_CYL^2 / 2, nt) rtol = 1e-14
        @test sol.boundary_area[:bottom] ≈ fill(Θ * _R_CYL^2 / 2, nt) rtol = 1e-14
        mean_T = [sum(snapshot(sol, k).T[on_axis]) / length(on_axis) for k = 1:nt]
        @test sol.boundary_T[:axis] ≈ mean_T rtol = 1e-14
        @test sol.extras.back_temperature == sol.boundary_T[:axis]
        # Heated from above, the axis column warms.
        @test mean_T[end] > mean_T[1]
    end
end

@testset "a meridian section: the axis reads plain means of no area, the sides surfaces of revolution: $(energy) form" for energy in
                                                                                                                           (
    :temperature,
    :enthalpy,
)
    _meridian_series(energy)
end

# A 1 cm line in cylindrical coordinates whose face at r = 0 is tagged
# `:axis`, and a planar 1 cm square of 2 × 2 cells whose left side is: there
# `:axis` names an ordinary tag, which takes a condition and may be the
# surface.
function _ordinary_axis()
    solid = Material(
        name = :solid,
        components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        reactions = (),
    )
    rz = _cylinder(2π)
    caught = @test_throws ArgumentError solve(rz; surface = :axis)
    message = sprint(showerror, caught.value)
    @test occursin("surface = :axis is the axis of the meridian section", message)
    @test occursin("have no area", message)

    line = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 6; coordinates = Cylindrical(), bottom = :axis),
        material = solid,
        bc_set = BoundaryConditionSet(
            thermal = (axis = AdiabaticBC(), top = HeatFluxBC(1e4)),
        ),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 800.0],
        tspan = (0.0, 2.0),
    )
    @test isempty(axis_faces(line.mesh.topology))
    sol = solve(line; surface = :axis, back = :top)
    @test succeeded(sol)
    @test sol.surface === :axis
    @test all(iszero, sol.boundary_area[:axis])
    @test all(isfinite, sol.surface_T)

    b = box_mesh([0.0, 0.005, 0.01], [0.0, 0.005, 0.01])
    sides = ((:axis, :right), (:bottom, :top))
    square = PyrolysisProblem(
        mesh = cell_mesh(
            b.positions,
            [c.nodes for c in b.topology.cells];
            tag = (i, k, s) -> sides[k][s+1],
        ),
        material = solid,
        bc_set = BoundaryConditionSet(thermal = (axis = HeatFluxBC(1e4),)),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 2.0),
    )
    @test isempty(axis_faces(square.mesh.topology))
    sol = solve(square; surface = :axis)
    @test succeeded(sol)
    @test sol.surface === :axis
    @test sol.boundary_area[:axis] ≈ fill(0.01, length(sol.t)) rtol = 1e-14
    @test sol.surface_T == sol.boundary_T[:axis]
    @test sol.extras.surface_heat_flux_net ≈ fill(1e4, length(sol.t)) rtol = 1e-12
end

@testset "the surface may not be a meridian section's axis; elsewhere :axis is an ordinary tag" begin
    _ordinary_axis()
end

# An inert solid between the radii 4 and 10 mm, half a metre deep, on a full
# ring of 2 × 12 cells and on sectors of 2 × 3 cells of 30° each, heated on
# the outer circle, every other side adiabatic.
const _R_POLAR = [0.004, 0.007, 0.01]
const _DEPTH_POLAR = 0.5
_polar(mesh, thermal) = PyrolysisProblem(
    mesh = mesh,
    material = Material(
        name = :solid,
        components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        reactions = (),
    ),
    bc_set = BoundaryConditionSet(thermal = thermal),
    T_initial = x -> 300.0 + 1e4 * (x[1] + 0.5x[2]),
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 2.0),
    output_times = collect(0.0:0.5:2.0),
)

# The full ring's circles close on themselves, so they have no position; its
# outer area is that of its chords, n_θ · 2 r_o sin(π/n_θ) Θ. On a sector each
# ray lies on a line through the centre, at the coordinate 0 along its
# normal, and the outer arc's chords, of equal angles, lie at r_o cos 15°
# times the cosine of their midpoints' angles from the bisector (−30°, 0°,
# 30°).
function _polar_series(energy)
    n_θ = 12
    r_i, r_o = _R_POLAR[1], _R_POLAR[end]
    ring = solve(
        _polar(
            annulus_mesh(_R_POLAR, n_θ; cross_section = _DEPTH_POLAR),
            (outer = HeatFluxBC(2e4), inner = AdiabaticBC()),
        );
        energy_state = energy,
        surface = :outer,
        back = :inner,
    )
    @test succeeded(ring)
    nt = length(ring.t)
    @test nt == 5
    for tag in (:inner, :outer)
        p = ring.boundary_position[tag]
        @test all(isnan, p.mean) && all(isnan, p.min) && all(isnan, p.max)
    end
    chords(r) = n_θ * 2r * sin(π / n_θ) * _DEPTH_POLAR
    @test ring.boundary_area[:outer] ≈ fill(chords(r_o), nt) rtol = 1e-13
    @test ring.boundary_area[:inner] ≈ fill(chords(r_i), nt) rtol = 1e-13
    @test ring.boundary_heat_flux[:outer].net ≈ fill(2e4, nt) rtol = 1e-12
    @test all(iszero, ring.boundary_heat_flux[:inner].net)
    @test all(isfinite, ring.boundary_T[:inner]) && all(isfinite, ring.boundary_T[:outer])
    @test ring.surface_T == ring.boundary_T[:outer]

    for θ1 in (0.0, π / 6)
        θ = θ1 .+ [0.0, π / 6, π / 3, π / 2]
        sector = solve(
            _polar(
                sector_mesh(_R_POLAR, θ; cross_section = _DEPTH_POLAR),
                (
                    outer = HeatFluxBC(2e4),
                    inner = AdiabaticBC(),
                    start = AdiabaticBC(),
                    stop = AdiabaticBC(),
                ),
            );
            energy_state = energy,
            surface = :outer,
        )
        @test succeeded(sector)
        @test length(sector.t) == nt
        start, stop = sector.boundary_position[:start], sector.boundary_position[:stop]
        if θ1 == 0
            # :start lies on y = 0, its normal (0, −1): the coordinate is ±0.
            @test all(iszero, start.mean) &&
                  all(iszero, start.min) &&
                  all(iszero, start.max)
        end
        for p in (start, stop), s in (p.mean, p.min, p.max)
            @test all(v -> abs(v) <= 1e-15 * r_o, s)
        end
        outer = sector.boundary_position[:outer]
        @test all(isfinite, outer.mean) &&
              all(isfinite, outer.min) &&
              all(isfinite, outer.max)
        d = r_o * cos(π / 12)
        @test outer.max ≈ fill(d, nt) rtol = 1e-13
        @test outer.min ≈ fill(d * cos(π / 6), nt) rtol = 1e-13
        @test outer.mean ≈ fill(d * (1 + 2cos(π / 6)) / 3, nt) rtol = 1e-13
        @test sector.boundary_area[:outer] ≈ fill(3 * 2r_o * sin(π / 12) * _DEPTH_POLAR, nt) rtol =
            1e-13
        @test sector.boundary_area[:start] ≈ fill((r_o - r_i) * _DEPTH_POLAR, nt) rtol =
            1e-13
    end
end

@testset "a ring's circles have no position, a sector's rays lie through its centre: $(energy) form" for energy in
                                                                                                         (
    :temperature,
    :enthalpy,
)
    _polar_series(energy)
end

# A 2 cm × 1 cm box of 4 × 4 cells of one inert solid conducting
# (k₁, k₂, k₃) W/(m·K) along the axes of `orientation`, heated on top, the
# other sides adiabatic (or under `thermal`).
const _AXIS_K = (1.2, 0.3, 0.75)
_axes_box(
    orientation;
    thermal = (top = RadiativeFluxBC(2e4) + RadiativeBC(T_inf = 300.0),),
) = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 5)),
    material = Material(
        name = :solid,
        components = (
            SolidComponent(:s, ρ = 800.0, c = 1200.0, k = PerAxis(_AXIS_K...), ε = 0.9),
        ),
        reactions = (),
    ),
    bc_set = BoundaryConditionSet(; thermal),
    T_initial = x -> 300.0 + 1e4 * x[2] + 5e3 * x[1],
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 2.0),
    output_times = collect(0.0:0.5:2.0),
    orientation = orientation,
)

# The surface's conductivity is the conductivity along its normal at every
# saved time: with the grain along x and the radial axis along y, k₂ on the
# top and k₁ on the right side; under a frame turned in the plane by θ, the
# top's n·K n = k₁ sin²θ + k₂ cos²θ.
function _axes_surface_conductivity(energy)
    k₁, k₂, _ = _AXIS_K
    along = _axes_box(grain_along(1; radial = 2))
    for (surface, k) in ((:top, k₂), (:right, k₁))
        sol = solve(along; energy_state = energy, surface)
        @test succeeded(sol)
        @test length(sol.t) == 5
        @test sol.extras.surface_conductivity ≈ fill(k, length(sol.t)) rtol = 1e-12
    end
    θ = 0.5
    turned = _axes_box(@SMatrix [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0])
    sol = solve(turned; energy_state = energy)
    @test succeeded(sol)
    @test length(sol.t) == 5
    k_n = k₁ * sin(θ)^2 + k₂ * cos(θ)^2
    @test sol.extras.surface_conductivity ≈ fill(k_n, length(sol.t)) rtol = 1e-12
end

@testset "an oriented box: the surface conductivity is the conductivity along the surface's normal at every saved time: $(energy) form" for energy in
                                                                                                                                            (
    :temperature,
    :enthalpy,
)
    _axes_surface_conductivity(energy)
end

using Pyrolysis.Assembly: residual!
using Pyrolysis.Integration: setup
using Pyrolysis.Kernels: ThermalBoundaryKernel, find_kernel, conducted_flux

# The box under a frame turned in the plane by 0.5 rad, its right side held at
# a temperature rising along it: at every saved time the conducted flux the
# outputs give for that side is the area-weighted mean of the flux the
# residual conducts through its faces at the saved state, whose cross part
# reads the held temperature's derivative along the side; the cross part read
# with the cells' fitted gradients gives another flux.
function _axes_held_conduction(energy)
    θ = 0.5
    held = DirichletThermalBC(AtFace((x, t) -> 400.0 + 4e3 * x[2]))
    problem = _axes_box(
        (@SMatrix [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]);
        thermal = (top = RadiativeFluxBC(2e4) + RadiativeBC(T_inf = 300.0), right = held),
    )
    sol = solve(problem; energy_state = energy)
    @test succeeded(sol)
    @test length(sol.t) == 5
    cp = setup(problem; energy_state = energy)
    topo = cp.def.setup.topology
    boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    faces = boundary_faces(topo, :right)
    du = similar(cp.u0)
    apart = 0.0
    # The states at the saved times: the solve's snapshots.
    store = sol.snapshots
    @test store.times == sol.t
    for (k, t) in enumerate(sol.t)
        residual!(du, store.states[k], cp.def, t, cp.ws)
        c, ds = cp.ws.contributions, cp.ws.derived
        A = ds.geometry.face_area
        mean(q) = sum(q(f) * A[f] for f in faces) / sum(A[f] for f in faces)
        residual = mean(f -> c.boundary_heat[f])
        @test sol.boundary_heat_flux[:right].conduction[k] ≈ residual rtol = 1e-12
        with_gradient = mean(f -> conducted_flux(boundary, c, ds, topo, f))
        apart = max(apart, abs(with_gradient - residual) / abs(residual))
    end
    @test apart > 1e-3
end

@testset "an oriented box held on one side: the outputs' conducted flux there is the residual's at every saved time: $(energy) form" for energy in
                                                                                                                                         (
    :temperature,
    :enthalpy,
)
    _axes_held_conduction(energy)
end

using ForwardDiff
using Pyrolysis.Assembly: buffers
using Pyrolysis.Kernels: boundary_energy_flux
using Pyrolysis.States: derive!

# An isotropic solid on a box sheared by `angle` degrees, heated on top and
# adiabatic elsewhere, its temperature varying along both axes.
_sheared_adiabatic(angle) = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 5);
        transform = x -> SVector(x[1] + tand(angle) * x[2], x[2]),
    ),
    material = Material(
        name = :solid,
        components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.5, ε = 0.9),),
        reactions = (),
    ),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = HeatFluxBC(5e4),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0 + 1e4 * x[2] + 3e3 * x[1],
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 2.0),
    output_times = collect(0.0:0.5:2.0),
)

const _ADIABATIC_TAGS = (:left, :right, :bottom)

# Through an adiabatic face of a skewed cell the outputs report the conduction
# at the face temperature the residual records there: the one through which
# the cell conducts nothing, the cell's temperature less the cross part's
# share, which a zero prescribed flux records too.
function _adiabatic_reported(angle, energy)
    problem = _sheared_adiabatic(angle)
    sol = solve(problem; energy_state = energy)
    @test succeeded(sol)
    @test length(sol.t) == 5
    for tag in _ADIABATIC_TAGS
        @test maximum(abs, sol.boundary_heat_flux[tag].conduction) <= 1e-9
    end
    cp = setup(problem; energy_state = energy)
    topo = cp.def.setup.topology
    material = cp.def.setup.material
    boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    du = similar(cp.u0)
    apart, conducted = 0.0, 0.0
    for (k, t) in enumerate(sol.t)
        residual!(du, sol.snapshots.states[k], cp.def, t, cp.ws)
        c, ds = cp.ws.contributions, cp.ws.derived
        for tag in _ADIABATIC_TAGS, f in boundary_faces(topo, tag)
            q, T_s =
                boundary_energy_flux(AdiabaticBC(), f, boundary, c, ds, topo, material, t)
            @test q == 0
            @test T_s == boundary_energy_flux(
                HeatFluxBC(0.0),
                f,
                boundary,
                c,
                ds,
                topo,
                material,
                t,
            )[2]
            @test c.T_face[f] == T_s
            conducted = max(conducted, abs(conducted_flux(boundary, c, ds, topo, f)))
            apart = max(apart, abs(T_s - ds.T[topo.faces[f].cells[1]]))
        end
    end
    @test conducted <= 1e-9
    # The cross part is not negligible: at the cell's own temperature the face
    # would conduct.
    @test apart > 1e-2
end

@testset "an adiabatic face of a box sheared by $(angle)° conducts nothing in the outputs: $(energy) form" for angle in
                                                                                                               (
        0.5,
        0.9,
    ),
    energy in (:temperature, :enthalpy)

    _adiabatic_reported(angle, energy)
end

struct _AdiabaticTag end

@testset "a line's adiabatic end records its cell's temperature, at a physical and a trial state: $(energy) form" for energy in
                                                                                                                      (
    :temperature,
    :enthalpy,
)
    line = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 5),
        material = Material(
            name = :solid,
            components = (SolidComponent(:s, ρ = 800.0, c = 1200.0, k = 0.5, ε = 0.9),),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(5e4), bottom = AdiabaticBC()),
        ),
        T_initial = z -> 300.0 + 1e4 * z,
        ξ_initial = [z -> 800.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(line; energy_state = energy)
    topo, layout = cp.def.setup.topology, cp.def.layout
    boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    f = only(boundary_faces(topo, :bottom))
    i = topo.faces[f].cells[1]
    n = length(cp.u0)
    parts(x) = (ForwardDiff.value(x), ForwardDiff.partials(x))
    parts(x::Float64) = (x,)
    for u in (copy(cp.u0), cp.u0 .* (1 .+ 0.03 .* sin.(1:n))),
        v in (u, [ForwardDiff.Dual{_AdiabaticTag}(u[j], sin(j), cos(j)) for j = 1:n])

        ds, c = buffers(cp.ws, cp.def, eltype(v))
        derive!(ds, v, layout, cp.def.setup)
        q, T_s = boundary_energy_flux(
            AdiabaticBC(),
            f,
            boundary,
            c,
            ds,
            topo,
            cp.def.setup.material,
            0.0,
        )
        @test parts(q) == parts(zero(eltype(ds.T)))
        @test parts(T_s) == parts(ds.T[i])
    end
end
