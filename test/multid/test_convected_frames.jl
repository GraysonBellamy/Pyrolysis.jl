using Test
using ForwardDiff
using LinearAlgebra
using SparseArrays
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Closures: PotentialClosure, LateralStretch
using Pyrolysis.Kernels:
    ConductionKernel, ConvectedFrames, FaceFrames, HeldFaces, TwoPoint, find_kernel
using Pyrolysis.Kernels: DepthStretch, HoopStretch, face_map_gradient
using Pyrolysis.Kernels: _frame, _out_of_plane, _with_stretch
using Pyrolysis.Assembly: residual!
using Pyrolysis.Integration: setup, consistent_state!
using Pyrolysis.ColoredJacobian:
    dense_jacobian, jacobian!, jac_prototype, compare_entries, missing_entries

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lateral_law.jl"))

# The frames of a material whose conductivity differs between its axes, convected with
# the mesh of a section that the column closure moves. The construction: the flux
# conducted through every face under posed motions of the nodes, the error of taking the
# material line at a face as the face's chord, and the first axis on the faces along the
# grain, posed and solved. The derivatives of a residual that reads those frames and what
# they cost it: the colored Jacobian against dense differentiation and inside its pattern
# at physical and trial states, the pattern an orientation leaves as it is, no
# allocations. The stretch of the direction a section does not resolve: the frame under
# the depth's stretch of a lateral shrinkage law, and the stretch along the circumference
# of a meridian section.

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

const _cf_forms = (:temperature, :enthalpy)

_cf_nodes(n, ℓ) = collect(range(0.0, ℓ; length = n + 1))

# ============================================================================
# A section held at a linear temperature field, its nodes posed
# ============================================================================

# The temperature field `T0 + G·x`.
struct _cf_Linear
    T0::Float64
    G::SVector{2,Float64}
end
(field::_cf_Linear)(x) = field.T0 + dot(field.G, x)

# An inert solid that conducts `k₁` along its grain and one across it, the grain along
# the first mesh axis, on `mesh`, which the column closure moves; every side held at
# `field`, read at the centre of each face where the face stands.
function _cf_held_section(mesh, k₁, field, energy)
    held = DirichletThermalBC(AtFace((x, t) -> field(x)))
    solid = SolidComponent(:solid, ρ = 1000.0, c = 1000.0, k = PerAxis(k₁, 1.0, 1.0))
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :solid, components = (solid,)),
        bc_set = BoundaryConditionSet(
            thermal = (top = held, bottom = held, left = held, right = held),
        ),
        T_initial = x -> field(x),
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
        orientation = grain_along(1; radial = 2),
    )
    return setup(problem; energy_state = energy, use_ale = true, closure = :column)
end

# Evaluates the residual of `cp` at the state whose nodes stand at the image under
# `motion` of their reference positions, each cell at the temperature of `field` at its
# centre there, and its masses those of the start.
function _cf_pose!(cp, motion, field)
    L, state_setup = cp.def.layout, cp.def.setup
    topo = state_setup.topology
    u, du = copy(cp.u0), similar(cp.u0)
    for nd = 1:n_nodes(topo)
        x = motion(SVector(ntuple(k -> cp.u0[position_index(L, nd, k)], 2)))
        for k = 1:2
            u[position_index(L, nd, k)] = x[k]
        end
    end
    residual!(du, u, cp.def, 0.0, cp.ws)
    centers = cp.ws.derived.geometry.cell_center
    for i = 1:n_cells(topo)
        m = ntuple(j -> u[mass_index(L, i, j)], n_components(L))
        u[energy_index(L, i)] =
            energy_state_value(energy_state(L), state_setup, field(centers[i]), m, i)
    end
    residual!(du, u, cp.def, 0.0, cp.ws)
    return nothing
end

# The flux conducted through every face at the state `cp` was last evaluated at, and the
# exact one of the gradient `G`, `−n·K G`: `K` conducts `k₁` along the unit vector `axis`
# gives at the face's centre and one across it.
function _cf_fluxes(cp, k₁, axis, G)
    g = cp.ws.derived.geometry
    faces = 1:n_faces(cp.def.setup.topology)
    exact = map(faces) do f
        e = axis(g.face_center[f])
        K = k₁ * e * e' + (I - e * e')
        -dot(g.face_normal[f], K * G)
    end
    return cp.ws.contributions.F_energy[faces], exact
end

# The faces whose edge lies along the grain in the reference mesh, and the others.
function _cf_families(mesh)
    topo = mesh.topology
    along = filter(1:n_faces(topo)) do f
        a, b = topo.faces[f].nodes
        mesh.positions[a][2] == mesh.positions[b][2]
    end
    return along, setdiff(1:n_faces(topo), along)
end

# The largest sine of the angle between the first axis of the frame at a face and the
# face's edge, over `faces`, at the state `cp` was last evaluated at.
function _cf_off_the_edge(cp, faces)
    ds, frames = cp.ws.derived, cp.def.setup.frames
    return maximum(faces) do f
        a, b = cp.def.setup.topology.faces[f].nodes
        t = normalize(ds.geometry.node_position[b] - ds.geometry.node_position[a])
        P = _frame(frames, ds, f)
        abs(P[1, 1] * t[2] - P[2, 1] * t[1])
    end
end

# ============================================================================
# Affine motions
# ============================================================================

# Uniform deformations `F` of a 2 cm × 1 cm slab about a point inside it, each with the
# direction it turns a grain along the first axis to: `F e₁`, normalized.
const _cf_affine_motions = (
    (
        "a rotation by 10°",
        SMatrix{2,2}(cosd(10), sind(10), -sind(10), cosd(10)),
        SVector(cosd(10), sind(10)),
    ),
    (
        "a rotation by 30°",
        SMatrix{2,2}(cosd(30), sind(30), -sind(30), cosd(30)),
        SVector(cosd(30), sind(30)),
    ),
    ("a rotation by 90°", SMatrix{2,2}(0.0, 1.0, -1.0, 0.0), SVector(0.0, 1.0)),
    ("the stretch diag(0.7, 1.3)", SMatrix{2,2}(0.7, 0.0, 0.0, 1.3), SVector(1.0, 0.0)),
    ("the shear x + 0.2 z", SMatrix{2,2}(1.0, 0.0, 0.2, 1.0), SVector(1.0, 0.0)),
    (
        "the shear z + 0.2 x",
        SMatrix{2,2}(1.0, 0.2, 0.0, 1.0),
        SVector(1.0, 0.2) / sqrt(1.04),
    ),
)
const _cf_slab_field = _cf_Linear(600.0, SVector(1.0e4, 6.0e3))
_cf_slab() = box_mesh(_cf_nodes(8, 0.02), _cf_nodes(4, 0.01))
_cf_about_a_point(F) = x -> SVector(0.013, 0.004) + F * (x - SVector(0.013, 0.004))

# The kernel and the state's setup hold one table of convected frames, with no stretch
# out of the plane of a planar section whose area no law changes; and at every face,
# inside and on the boundary, the flux of the linear field is that of the reference
# tensor turned with the body, its first axis along `F e₁` and its second normal to it.
# An affine motion has one gradient everywhere, so these fluxes say that the frame
# follows the motion and not where on the mesh its gradient is taken.
function _cf_turned_with_the_body(energy)
    cp = _cf_held_section(_cf_slab(), 4.0, _cf_slab_field, energy)
    frames = cp.def.setup.frames
    @test frames isa ConvectedFrames
    @test frames.stretch === nothing
    @test find_kernel(ConductionKernel, cp.def.kernels).frames === frames
    @testset "$name" for (name, F, e) in _cf_affine_motions
        _cf_pose!(cp, _cf_about_a_point(F), _cf_slab_field)
        flux, exact = _cf_fluxes(cp, 4.0, x -> e, _cf_slab_field.G)
        @test maximum(abs, flux - exact) / maximum(abs, exact) <= 1e-12
    end
    return nothing
end

@testset "under a uniform deformation every face conducts by the tensor turned with the body, $energy form" for energy in
                                                                                                                _cf_forms

    _cf_turned_with_the_body(energy)
end

# ============================================================================
# Curved rows
# ============================================================================

# The unit square shrunk across its rows by the fraction `a sin(π x)` of their height.
_cf_shrink(a) = x -> SVector(x[1], x[2] * (1 - a * sinpi(x[1])))

# The direction at the point `x` of the shrunk square of the material lines that lie
# along the first axis before the shrink.
function _cf_shrunk_line(a, x)
    height = x[2] / (1 - a * sinpi(x[1]))
    return normalize(SVector(1.0, -a * π * height * cospi(x[1])))
end

const _cf_square_field = _cf_Linear(400.0, SVector(100.0, 60.0))
_cf_square() = box_mesh(_cf_nodes(64, 1.0), _cf_nodes(64, 1.0))

# The largest error of the flux on a mesh of 64 × 64 cells over the largest exact flux
# of its family of faces, as a study of the construction on the same square recorded it:
# the shrink, the ratio of the conductivities, the error on the faces along the grain
# and on those across it.
const _cf_recorded = (
    (0.3, 1e2, 0.00869, 1.99e-4),
    (0.3, 1e3, 0.0888, 2.01e-4),
    (0.3, 1e4, 0.946, 2.01e-4),
    (0.5, 1e2, 0.0160, 1.99e-4),
    (0.5, 1e3, 0.162, 2.01e-4),
    (0.5, 1e4, 1.02, 2.01e-4),
)

# On curved rows the frame at a face along the grain takes the face's chord for the
# material line there, whose direction at the face's centre differs by an angle of
# second order in the cell's width; the flux errs by that angle times the ratio of the
# conductivities. The recorded errors are held to a tenth from above and from below: a
# regression of what the chord costs and no bound on it, which a construction closer to
# the material line fails as surely as one further from it.
function _cf_error_of_the_chord(energy)
    mesh = _cf_square()
    along, across = _cf_families(mesh)
    for ratio in (1e2, 1e3, 1e4)
        cp = _cf_held_section(mesh, ratio, _cf_square_field, energy)
        for (a, r, on_rows, on_columns) in _cf_recorded
            r == ratio || continue
            @testset "shrink $a, ratio $ratio" begin
                _cf_pose!(cp, _cf_shrink(a), _cf_square_field)
                flux, exact =
                    _cf_fluxes(cp, ratio, x -> _cf_shrunk_line(a, x), _cf_square_field.G)
                largest(faces) =
                    maximum(f -> abs(flux[f] - exact[f]), faces) /
                    maximum(f -> abs(exact[f]), faces)
                @test 0.9 * on_rows <= largest(along) <= 1.1 * on_rows
                @test 0.9 * on_columns <= largest(across) <= 1.1 * on_columns
            end
        end
    end
    return nothing
end

@testset "on a square shrunk across its rows the flux errs by the recorded error of the face's chord, $energy form" for energy in
                                                                                                                        _cf_forms

    _cf_error_of_the_chord(energy)
end

# ============================================================================
# The first axis on the faces along the grain
# ============================================================================

# On a face whose reference edge lies along the grain the convected frame's first axis is
# the face's own edge, whatever the motion.
function _cf_first_axis_is_the_edge(energy)
    slab = _cf_slab()
    along, _ = _cf_families(slab)
    @test length(along) == 8 * 5
    cp = _cf_held_section(slab, 4.0, _cf_slab_field, energy)
    @testset "the slab under $name" for (name, F, _) in _cf_affine_motions
        _cf_pose!(cp, _cf_about_a_point(F), _cf_slab_field)
        @test _cf_off_the_edge(cp, along) <= 1e-14
    end
    square = _cf_square()
    along, _ = _cf_families(square)
    @test length(along) == 64 * 65
    cp = _cf_held_section(square, 1e2, _cf_square_field, energy)
    @testset "the square shrunk by $a" for a in (0.3, 0.5)
        _cf_pose!(cp, _cf_shrink(a), _cf_square_field)
        @test _cf_off_the_edge(cp, along) <= 1e-14
    end
    return nothing
end

@testset "on a face along the grain the convected frame's first axis is the face's edge, $energy form" for energy in
                                                                                                           _cf_forms

    _cf_first_axis_is_the_edge(energy)
end

# Wood that chars and releases a gas, four times as conductive along its grain as across
# it, on a 2 cm × 1 cm slab of 20 × 10 cells whose columns are pinned at the bottom, the
# grain along the rows. The left half of the top is heated, the other half exchanges
# with the surroundings alone and the other sides are adiabatic, so the left columns
# shrink ahead of the right ones and the rows between them tilt.
function _cf_half_heated_slab()
    wood = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = PerAxis(0.6, 0.15, 0.15),
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 0.0,
        ρ = 150.0,
        c = 1100.0,
        k = PerAxis(0.32, 0.08, 0.08),
        ε = 0.95,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    charring = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    top =
        RadiativeFluxBC(AtFace((x, t) -> x[1] < 0.01 ? 8e4 : 0.0)) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)
    return PyrolysisProblem(
        mesh = box_mesh(_cf_nodes(20, 0.02), _cf_nodes(10, 0.01)),
        material = Material(
            name = :wood,
            components = (wood, char, gas),
            reactions = (charring,),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = top,)),
        T_initial = x -> 450.0,
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 26.0),
        orientation = grain_along(1; radial = 2),
    )
end

# At every saved time of the half-heated slab's solve, the largest angle [°] of a row's
# face from the row's direction at the start, and the largest sine of the angle between
# the frame's first axis and the face's edge over the same faces.
function _cf_solved_rows(energy)
    problem = _cf_half_heated_slab()
    options = (; energy_state = energy, use_ale = true, closure = :column)
    sol = solve(problem; options..., saveat = 1.0)
    cp = setup(problem; options...)
    topo = problem.mesh.topology
    along, _ = _cf_families(problem.mesh)
    du = similar(cp.u0)
    rows = map(sol.snapshots.times, sol.snapshots.states) do t, u
        residual!(du, u, cp.def, t, cp.ws)
        x = cp.ws.derived.geometry.node_position
        tilt = maximum(along) do f
            a, b = topo.faces[f].nodes
            Δ = x[b] - x[a]
            atand(abs(Δ[2]), abs(Δ[1]))
        end
        (; t, tilt, off_the_edge = _cf_off_the_edge(cp, along))
    end
    return sol, rows
end

# The first axis is the face's edge along a solve too, at every saved time up to the
# first at which a row has tilted by more than 10°: on level rows the edge is the
# reference axis, and a frame that never turned would lie along it.
function _cf_first_axis_along_a_solve(energy)
    sol, rows = _cf_solved_rows(energy)
    @test sol.retcode === :Success
    @test map(r -> r.t, rows) == 0:26
    @test maximum(r -> r.tilt, rows) > 10
    tilted = something(findfirst(r -> r.tilt > 10, rows), length(rows))
    @test maximum(r -> r.off_the_edge, rows[1:tilted]) <= 1e-14
    return nothing
end

if !_fast()
    @testset "along a solve whose rows tilt the convected frame's first axis is the face's edge, $energy form" for energy in
                                                                                                                   _cf_forms

        _cf_first_axis_along_a_solve(energy)
    end
end

# ============================================================================
# Sections of a charring wood with one side held
# ============================================================================

# A charring wood whose gas does not move, its solids four times more conductive along
# the grain than across it, or, not `oriented`, of the conductivity across it alone.
function _cf_wood(; oriented = true, law = nothing)
    k(across) = oriented ? PerAxis(4 * across, across, across) : across
    solid(name, ρ_intrinsic, ρ, c, across, ε) =
        SolidComponent(name; ρ_intrinsic, λ = 0.0, ρ, c, k = k(across), ε)
    return Material(
        name = :wood,
        components = (
            solid(:wood, 1500.0, 500.0, 1500.0, 0.15, 0.9),
            solid(:char, 1800.0, 150.0, 1100.0, 0.08, 0.95),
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
        lateral_shrinkage_law = law,
    )
end

_cf_held(T) = DirichletThermalBC(AtFace((x, t) -> T(x)))

# A lattice of 4 × 4 cells over 2 cm × 1 cm of the wood, two of its sides heated and
# `held` the side under a prescribed temperature, which varies along it.
_cf_section(orientation, held; oriented, options...) = PyrolysisProblem(;
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 5); options...),
    material = _cf_wood(; oriented),
    bc_set = BoundaryConditionSet(
        thermal = (; top = lateral_top(), right = lateral_top(), held...),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 3e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 2.0),
    orientation = oriented ? orientation : nothing,
)

# A planar section with its grain along its rows, and a meridian section from its axis
# of revolution with its grain along that axis.
_cf_planar(; oriented = true) = _cf_section(
    grain_along(1; radial = 2),
    (left = _cf_held(x -> 600.0 + 2e4 * x[2]),);
    oriented,
)
_cf_meridian(; oriented = true) = _cf_section(
    grain_along(2; radial = 1),
    (bottom = _cf_held(x -> 600.0 + 3e3 * x[1]),);
    oriented,
    coordinates = Cylindrical(),
)
const _cf_decks = (
    ("a slab with one side held", _cf_planar, false),
    ("a meridian section with its base held", _cf_meridian, true),
)

# An inert slab of 8 × 4 cells, four times more conductive along its rows than across
# them, its four sides held at the linear field it starts from.
function _cf_linear_slab()
    T(x) = 600.0 + 1e4 * x[1] + 6e3 * x[2]
    held = _cf_held(T)
    return PyrolysisProblem(
        mesh = box_mesh(range(0.0, 0.02; length = 9), range(0.0, 0.01; length = 5)),
        material = Material(
            name = :solid,
            components = (
                SolidComponent(
                    :solid,
                    ρ = 1000.0,
                    c = 1000.0,
                    k = PerAxis(4.0, 1.0, 1.0),
                    ε = 0.9,
                ),
            ),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (top = held, bottom = held, left = held, right = held),
        ),
        T_initial = T,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
        orientation = grain_along(1; radial = 2),
    )
end

_cf_moving(problem, energy) =
    setup(problem; energy_state = energy, use_ale = true, closure = :column)

_cf_conduction(cp) = find_kernel(ConductionKernel, cp.def.kernels)

# ============================================================================
# The colored Jacobian against dense differentiation
# ============================================================================

# Every cell hot, partly converted and at its own temperature, the multipliers
# consistent with its strain rates.
function _cf_hot_state(cp)
    L, s = cp.def.layout, cp.def.setup
    u = copy(cp.u0)
    for i = 1:n_cells(L)
        m = (300.0, 40.0, 1.0) .* s.reference.volume[i]
        for j in eachindex(m)
            u[mass_index(L, i, j)] = m[j]
        end
        T = 850.0 + 20.0 * sin(i)
        u[energy_index(L, i)] = energy_state_value(energy_state(L), s, T, m, i)
    end
    consistent_state!(u, cp.def, cp.ws, 0.5)
    return u
end

# States a Newton iterate may reach and no solution does, on the lattice of 5 × 5
# nodes, the multipliers a smooth nonzero field so that the relative fluxes carry
# something: the edge of a face or the line between two cells' centres, whose current
# directions a face's frame is formed from, shrinks to nothing or turns over. On a
# `meridian` section also a cell whose outer edge lies on the axis and a node at a
# negative radius.
function _cf_trial_states(cp, meridian)
    L = cp.def.layout
    base = copy(cp.u0)
    for i = 1:n_cells(L)
        base[multiplier_index(L, i)] = 1e-7 * sin(1.3i)
    end
    node(a, b) = a + (b - 1) * 5
    P(a, b) = SVector(ntuple(k -> cp.u0[position_index(L, node(a, b), k)], 2))
    function moved(moves...)
        u = copy(base)
        for (nd, x) in moves, k = 1:2
            u[position_index(L, nd, k)] = x[k]
        end
        return u
    end
    # Cell 5 begins the second row: on a meridian section it lies on the axis.
    emptied = copy(base)
    for j = 1:n_components(L)
        emptied[mass_index(L, 5, j)] = -1e-3 * cp.u0[mass_index(L, 5, j)]
    end
    states = [
        "a stirred start" => base,
        "a collapsed face" => moved(node(3, 3) => P(3, 4)),
        "a face 1e-13 of its length" =>
            moved(node(3, 3) => P(3, 4) - 1e-13 * (P(3, 4) - P(3, 3))),
        "a flattened cell" => moved(node(3, 4) => P(3, 3), node(4, 4) => P(4, 3)),
        "an inverted cell" => moved(
            node(3, 4) => P(3, 3) - 0.6 * (P(3, 4) - P(3, 3)),
            node(4, 4) => P(4, 3) - 0.6 * (P(4, 4) - P(4, 3)),
        ),
        "a cell collapsed to a point" =>
            moved(node(3, 3) => P(4, 4), node(4, 3) => P(4, 4), node(3, 4) => P(4, 4)),
        "a bow tie" => moved(node(3, 3) => P(4, 3), node(4, 3) => P(3, 3)),
        "a cell folded onto its neighbour" =>
            moved(node(3, 5) => P(3, 3), node(4, 5) => P(4, 3)),
        "a cell emptied" => emptied,
    ]
    meridian || return states
    push!(
        states,
        "a cell on the axis whose outer edge lies on the axis" =>
            moved(node(2, 3) => P(1, 3), node(2, 4) => P(1, 4)),
        "a node at a negative radius" =>
            moved(node(3, 3) => SVector(-0.2 * P(3, 3)[1], P(3, 3)[2])),
    )
    return states
end

# At `u`: the residual, the dense and the colored Jacobian finite, and the frame of every
# face, those on the axis of a meridian section included, which no flux reads; no entry
# of the dense Jacobian outside the pattern but in the columns of the positions the
# closure holds, which the colored one stores as zeros; the two equal to 1e-12 of an
# entry or of its row's largest. Returns the largest of those differences.
function _cf_contained(cp, u; t = 0.5)
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    du = similar(u)
    residual!(du, u, def, t, ws)
    @test all(isfinite, du)
    @test all(isfinite, ws.derived.frame)
    Jd = dense_jacobian(def, ws, u, t)
    @test all(isfinite, Jd)
    # Every stored entry starts off zero, so that one the passes leave unwritten shows.
    J = jac_prototype(cj)
    fill!(nonzeros(J), 1.0)
    jacobian!(J, cj, u, t)
    @test all(isfinite, nonzeros(J))
    free = without_held_columns(Jd, cp, u, t; J)
    @test isempty(missing_entries(free, cj.pattern))
    compared = compare_entries(Matrix(J), free; rtol = 1e-12)
    @test compared.passed
    return 1e-12 * compared.worst_ratio
end

function _cf_against_dense(name, build, meridian, energy)
    cp = _cf_moving(build(), energy)
    frames = _cf_conduction(cp).frames
    @test frames isa ConvectedFrames
    @test frames === cp.def.setup.frames
    @test frames.held isa HeldFaces
    @test frames.stretch isa (meridian ? HoopStretch : Nothing)
    states = ["the start" => copy(cp.u0), "a hot state" => _cf_hot_state(cp)]
    append!(states, _cf_trial_states(cp, meridian))
    worst, at = 0.0, "none"
    for (state, u) in states
        @testset "$state" begin
            difference = _cf_contained(cp, u)
            difference > worst && ((worst, at) = (difference, state))
        end
    end
    @info "$name under convected frames, $energy form: the colored Jacobian against the dense one" states =
        length(states) colors = cp.jacobian.n_colors largest_difference = worst at
end

@testset "under convected frames the colored Jacobian equals the dense one at physical and trial states: $(name), $(energy) form" for (
        name,
        build,
        meridian,
    ) in _cf_decks,
    energy in _cf_forms

    _cf_against_dense(name, build, meridian, energy)
end

# A face's frame reads the nodes of its two cells, which every row that reads the
# face's flux reads already: the pattern and its coloring are those of the deck whose
# conductivity is the same in every direction.
function _cf_pattern(name, build, energy)
    convected = _cf_moving(build(), energy)
    isotropic = _cf_moving(build(; oriented = false), energy)
    @test convected.def.setup.frames isa ConvectedFrames
    @test isotropic.def.setup.frames === nothing
    @test _cf_conduction(isotropic).frames === nothing
    @test convected.jacobian.pattern == isotropic.jacobian.pattern
    @test convected.jacobian.n_colors == isotropic.jacobian.n_colors
    @info "the pattern of $name, $energy form, under convected frames and isotropic" nonzeros =
        (nnz(convected.jacobian.pattern), nnz(isotropic.jacobian.pattern)) colors =
        (convected.jacobian.n_colors, isotropic.jacobian.n_colors)
end

@testset "an orientation adds no entry to the pattern of a moving mesh: $(name), $(energy) form" for (
        name,
        build,
        _,
    ) in _cf_decks,
    energy in _cf_forms

    _cf_pattern(name, build, energy)
end

# ============================================================================
# Allocations
# ============================================================================

# Allocations of one residual and one colored Jacobian at `u` after warm-up, measured
# inside a function.
function _cf_allocations(cp, u)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 0.0, cp.ws)
    jacobian!(J, cp.jacobian, u, 0.0)
    jacobian!(J, cp.jacobian, u, 0.0)
    return (
        @allocated(residual!(du, u, cp.def, 0.0, cp.ws)),
        @allocated(jacobian!(J, cp.jacobian, u, 0.0)),
    )
end

# On the moving mesh the frames are convected and hold the faces under a prescribed
# temperature; on the fixed one they are a table, and every face being K-orthogonal the
# conduction is the two-point flux.
function _cf_no_allocations(problem, moving, energy)
    cp = moving ? _cf_moving(problem, energy) : setup(problem; energy_state = energy)
    frames = _cf_conduction(cp).frames
    if moving
        @test frames isa ConvectedFrames
        @test frames.held isa HeldFaces
    else
        @test frames isa TwoPoint{<:FaceFrames}
        @test cp.def.setup.frames === nothing
    end
    @test _cf_allocations(cp, copy(cp.u0)) == (0, 0)
end

@testset "no allocations under the material's frames with held faces: $(name), $(moving ? "moving" : "fixed"), $(energy) form" for (
        name,
        build,
    ) in (
        ("a slab with its four sides held", _cf_linear_slab),
        (name => build for (name, build, _) in _cf_decks)...,
    ),
    moving in (true, false),
    energy in _cf_forms

    _cf_no_allocations(build(), moving, energy)
end

# ============================================================================
# The stretch of the direction the section does not resolve
# ============================================================================

# The stretch along the circumference: the radius of a face's centre over its radius in
# the reference mesh, and one, whatever the radius, at a face the reference mesh has on
# the axis; at a dual number the ratio carries its derivative and the constant none.
function _cf_hoop_stretch()
    stretch = HoopStretch([0.016, 0.0])
    at(r) = (; face_center = [SVector(r, 0.002), SVector(zero(r), 0.004)])
    past(r) = (; face_center = [SVector(r, 0.002), SVector(r, 0.004)])
    @test _out_of_plane(stretch, nothing, at(0.012), 1) == 0.012 / 0.016
    @test _out_of_plane(stretch, nothing, at(0.012), 2) === 1.0
    @test _out_of_plane(stretch, nothing, past(0.012), 2) === 1.0
    r = ForwardDiff.Dual(0.012, 1.0, 0.0)
    s = _out_of_plane(stretch, nothing, at(r), 1)
    @test ForwardDiff.value(s) == 0.012 / 0.016
    @test ForwardDiff.partials(s) == ForwardDiff.partials(r) / 0.016
    for g in (at(r), past(r))
        s = _out_of_plane(stretch, nothing, g, 2)
        @test s isa typeof(r)
        @test ForwardDiff.value(s) == 1
        @test iszero(ForwardDiff.partials(s))
    end
end

@testset "the stretch along the circumference is the ratio of a face's radii, and one on the axis" begin
    _cf_hoop_stretch()
end

# The grain turned by 30° out of the plane of the section, towards its depth.
const _cf_out_of_plane = @SMatrix [
    cosd(30.0) 0.0 -sind(30.0)
    0.0 1.0 0.0
    sind(30.0) 0.0 cosd(30.0)
]

# The wood under the lateral shrinkage law on a slab of 8 × 4 cells, 2 cm × 1 cm, its
# start uniform across it and its top heated evenly, its other sides given no condition.
_cf_shrinking_slab(orientation) = PyrolysisProblem(;
    mesh = box_mesh(range(0.0, 0.02; length = 9), range(0.0, 0.01; length = 5)),
    material = _cf_wood(; law = lateral_law),
    bc_set = BoundaryConditionSet(thermal = (top = lateral_top(),)),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 450.0 - 1e4 * x[2], x -> 15.0 + 1e3 * x[2], x -> 0.5],
    tspan = (0.0, 10.0),
    orientation,
)

# The in-plane rows of the reference frame at face `f` convected by the map's gradient
# there with the stretch `s` of the depth.
function _cf_convected(frames, g, topo, f, s)
    o, nb = topo.faces[f].cells
    n₁, n₂ = topo.faces[f].nodes
    c = nb == 0 ? g.face_center[f] : g.cell_center[nb]
    F = face_map_gradient(
        g.node_position[n₁],
        g.node_position[n₂],
        g.cell_center[o],
        c,
        frames.inverse[f],
    )
    return material_axes(_with_stretch(F, s), frames.reference[f])[SOneTo(2), :]
end

# The state `u` with its nodes at the image of the reference mesh under an even strain:
# every row stretched by `s` about the middle of the section, the plane it shrinks
# towards, and level at the height its first node has in `u`.
function _cf_evenly_strained(cp, u, s)
    L, topo = cp.def.layout, cp.def.setup.topology
    rows = Dict{Float64,Float64}()
    v = copy(u)
    for nd = 1:n_nodes(topo)
        x, z = position_index(L, nd, 1), position_index(L, nd, 2)
        v[x] = 0.01 + s * (cp.u0[x] - 0.01)
        v[z] = get!(rows, cp.u0[z], u[z])
    end
    return v
end

# After 10 s the depth and the width of the rows have followed the law: the stretch every
# face takes for the depth is `√(A/A₀)`, `A` the area of the state. A section strained by
# `diag(λ, ζ)` at every face and its depth by `λ` convects a grain in the plane of the
# rows and the depth onto itself, so its frames are the reference ones; a frame that left
# the depth unstretched would turn the grain that leaves the section's plane, and that
# one alone. The frames are held to the reference ones on the end state with its nodes
# placed at that strain. On the solved state itself their distance is reported and not
# asserted: the depth follows the area's law at once while the lateral positions are
# integrated in time, so the two stretches agree to the integrator's accuracy alone.
function _cf_depth_stretch(name, orientation, leaves_plane, energy)
    problem = _cf_shrinking_slab(orientation)
    cp = setup(problem; use_ale = true, energy_state = energy)
    L, topo = cp.def.layout, cp.def.setup.topology
    closure, frames = cp.def.closure, cp.def.setup.frames
    @test closure isa PotentialClosure
    @test closure.lateral isa LateralStretch
    @test frames isa ConvectedFrames
    @test frames.stretch isa DepthStretch

    sol = solve(problem; use_ale = true, energy_state = energy)
    @test sol.retcode === :Success
    @test sol.t[end] == 10.0
    u = sol.raw_solution.u[end]
    residual!(similar(u), u, cp.def, 10.0, cp.ws)
    ds = cp.ws.derived
    s = sqrt(u[area_index(L)] / topo.cross_section)
    @test s < 1
    faces = 1:n_faces(topo)
    off_the_law =
        maximum(abs(_out_of_plane(frames.stretch, ds, ds.geometry, f) - s) for f in faces)
    @test off_the_law <= 1e-14

    difference(frame) =
        maximum(maximum(abs, _frame(frames, ds, f) - frame(f)) for f in faces)
    solved = difference(f -> frames.reference[f][SOneTo(2), :])
    unstretched = difference(f -> _cf_convected(frames, ds.geometry, topo, f, 1.0))
    leaves_plane && @test unstretched > 1e-2

    jacobian = _cf_contained(cp, u; t = 10.0)
    @test _cf_allocations(cp, u) == (0, 0)

    # The residual at the placed nodes forms their frames in the same buffer.
    v = _cf_evenly_strained(cp, u, s)
    residual!(similar(v), v, cp.def, 10.0, cp.ws)
    evenly_strained = difference(f -> frames.reference[f][SOneTo(2), :])
    @test evenly_strained <= 1e-12
    @info "$name under the lateral law, $energy form, at 10 s" steps =
        (sol.statistics.accepted, sol.statistics.rejected) depth_stretch = s off_the_law unstretched from_reference =
        (; solved, evenly_strained) jacobian
end

if !_fast()
    @testset "under a lateral shrinkage law the convected frame takes the depth's stretch: $(name), $(energy) form" for (
            name,
            orientation,
            leaves_plane,
        ) in (
            ("the grain along the rows", grain_along(1; radial = 2), false),
            ("the grain 30° out of the plane", _cf_out_of_plane, true),
        ),
        energy in _cf_forms

        _cf_depth_stretch(name, orientation, leaves_plane, energy)
    end
end
