using Test
using LinearAlgebra: dot
using Logging: NullLogger, with_logger
using SparseArrays: nonzeros
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.States: state_length, component_enthalpies
using Pyrolysis.Physics: TransportFailure
using Pyrolysis.Assembly: residual!, buffers
using Pyrolysis.Kernels:
    GasTransportKernel,
    ThermalBoundaryKernel,
    Contributions,
    contribute!,
    face_peclet,
    find_kernel,
    conducted_flux,
    boundary_condition,
    bound_condition,
    FaceFrames,
    ConvectedFrames,
    axis_conductivities,
    axis_weights,
    ConductionKernel,
    TwoPoint
using Pyrolysis.Integration: setup, consistent_state!, PreparedProblem
using Pyrolysis.ColoredJacobian:
    dense_jacobian,
    missing_entries,
    compare_entries,
    jac_prototype,
    jacobian!,
    jacobian_pattern

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

const _MODELS = (:lumped, :darcy, :dusty)
const _FORMS = (:temperature, :enthalpy)
const _R = 8.31446261815324

# `problem` set up on a mesh the column closure moves, or on a fixed one. The graded
# starts leave the cells short of full: a moving set-up warns of it, which the log
# leaves out.
const _MOVING = (; use_ale = true, closure = :column)
_set_up(problem, energy, moving) =
    moving ?
    with_logger(() -> setup(problem; _MOVING..., energy_state = energy), NullLogger()) :
    setup(problem; use_ale = false, energy_state = energy)

# A wood that chars and makes a pyrolysis gas (wood, char, the gas, air in its
# pores) under one of the three transport models: the lumped law with the gas
# transfer coefficient alone, the lumped law with Darcy flow, the dusty-gas
# law. `reacting = false` takes the reaction out. `oriented` gives the
# conductivity, the gas transfer coefficient and the permeability per material
# axis, with ratios up to 1000 between axes and the two solids' anisotropies
# differing (under the dusty-gas law each axis's permeability a positive
# constant, from which the capillary diameter follows); `one_conductivity`
# leaves the conductivity one law along every axis.
_axes(v, r) = PerAxis(r[1] * v, r[2] * v, r[3] * v)
function _wood(model; reacting = true, oriented = false, one_conductivity = false)
    λ, κ, transport = if model === :lumped
        1e-5, 0.0, LumpedTransfer()
    elseif model === :darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0, 1e-13, DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end
    kw, kc, λw, κw, λc, κc =
        oriented ?
        (
            PerAxis((0.20, 2.5e-4), 0.15, 0.12),
            PerAxis(0.12, 0.08, 0.07),
            _axes(λ, (100.0, 1.0, 2.0)),
            _axes(κ, (1e3, 1.0, 3.0)),
            _axes(3λ, (20.0, 1.0, 1.5)),
            _axes(10κ, (30.0, 1.0, 2.0)),
        ) : ((0.10, 1e-4), 0.08, λ, κ, 3λ, 10κ)
    one_conductivity && ((kw, kc) = ((0.10, 1e-4), 0.08))
    virgin = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = kw,
        ε = 0.9,
        λ = λw,
        κ = κw,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = kc,
        ε = 0.95,
        λ = λc,
        κ = κc,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :wood,
        components = (virgin, char, gas, air),
        reactions = reacting ? (rxn,) : (),
        gas_transport = transport,
    )
end

# An inert wood of constant conductivities with gas and air in its pores, so
# that a uniform composition has one conductivity at every temperature.
_inert_wood(k) = Material(
    name = :wood,
    components = (
        SolidComponent(
            :wood;
            ρ_intrinsic = 1500.0,
            ρ = 500.0,
            c = 1500.0,
            k,
            ε = 0.9,
            λ = 1e-6,
            κ = 1e-13,
        ),
        GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.026),
        GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026),
    ),
    gas_transport = LumpedTransfer(),
)

_heated() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)
_side() = ConvectiveBC(h = 10.0, T_inf = 300.0)
_air(; P = 101325.0) = GasReservoir(P = P, T = 300.0, mole_fractions = (air = 1.0,))
# Three kinds of exchange: a reservoir of air through the analogy film, a
# hydraulic resistance to air, a reservoir of gas and air in direct contact.
_film() = AmbientGasBC(_air())
_resist() = ConvectivePressureBC(_air(); resistance = 5e7, flow = :mass)
_direct() = AmbientGasBC(
    GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7));
    film = nothing,
)

# A start graded along `coord` of the position (the last coordinate unless
# given), the material under `orientation` where one is given.
_T(s) = 600.0 + 2e4 * s
const _ξ = (s -> 450.0 - 1e4 * s, s -> 15.0 + 1e3 * s, s -> 0.5 + 20s, s -> 0.4)
_problem(mesh, material, thermal, mass; coord = x -> x[end], orientation = nothing) =
    PyrolysisProblem(;
        mesh,
        material,
        bc_set = BoundaryConditionSet(; thermal, mass),
        T_initial = x -> _T(coord(x)),
        ξ_initial = [x -> f(coord(x)) for f in _ξ],
        tspan = (0.0, 1.0),
        orientation,
    )

# A 4 cm × 1 cm box of `cells` cells, its columns sheared by `shear` degrees
# (x ↦ x + z tan(shear)): the top heated, both sides convective, all three
# open (the top through the film, :left a resistance, :right in direct
# contact); the bottom adiabatic and impermeable. `oriented`: the per-axis
# wood with its first axis along x and its second along z, and :left open
# through the film. `sealed`: every side impermeable.
function _box(
    model;
    shear = 0.0,
    oriented = false,
    one_conductivity = false,
    sealed = false,
    cells = (6, 4),
)
    x = collect(range(0.0, 0.04; length = cells[1] + 1))
    z = collect(range(0.0, 0.01; length = cells[2] + 1))
    a = tand(shear)
    mesh = box_mesh(x, z; transform = p -> SVector(p[1] + a * p[2], p[2]))
    open = (
        top = _film(),
        bottom = ImpermeableBC(),
        left = oriented ? _film() : _resist(),
        right = _direct(),
    )
    return _problem(
        mesh,
        _wood(model; oriented, one_conductivity),
        (top = _heated(), bottom = AdiabaticBC(), left = _side(), right = _side()),
        sealed ? map(_ -> ImpermeableBC(), open) : open;
        orientation = oriented ? grain_along(1; radial = 2) : nothing,
    )
end

# The annulus from 1 cm to 2 cm of 4 rings of 24 cells, the per-axis wood with
# its rings about the centre: the outer ring heated and open through the film,
# the inner convective and in direct contact.
_annulus(model) = _problem(
    annulus_mesh(collect(range(0.01, 0.02; length = 5)), 24),
    _wood(model; oriented = true),
    (outer = _heated(), inner = _side()),
    (outer = _film(), inner = _direct());
    coord = x -> sqrt(x[1]^2 + x[2]^2) - 0.01,
    orientation = rings_about((0.0, 0.0)),
)

# The meridian section from the axis, 4 radial × `layers` axial cells of a 2 cm
# radius and 1 cm height: the top (heated, the film) and the outer radius
# (convective, in direct contact) open, the bottom closed. `oriented`: the
# per-axis wood with its rings about the axis of revolution, its grain along it.
_meridian(model; layers = 6, oriented = false) = _problem(
    box_mesh(
        collect(range(0.0, 0.02; length = 5)),
        collect(range(0.0, 0.01; length = layers + 1));
        coordinates = Cylindrical(),
    ),
    _wood(model; oriented),
    (top = _heated(), right = _side(), bottom = AdiabaticBC()),
    (top = _film(), right = _direct(), bottom = ImpermeableBC());
    orientation = oriented ? rings_about((0.0, 0.0); grain = 2) : nothing,
)

# Hexahedra 2 × 2 × 3 (2 cm × 2 cm × 1 cm): the top heated and open through
# the film, :left convective and open through a resistance, the bottom
# closed, the other sides adiabatic and impermeable.
_hexa(model) = _problem(
    box_mesh(
        collect(range(0.0, 0.02; length = 3)),
        collect(range(0.0, 0.02; length = 3)),
        collect(range(0.0, 0.01; length = 4)),
    ),
    _wood(model),
    (top = _heated(), left = _side(), bottom = AdiabaticBC()),
    (top = _film(), left = _resist(), bottom = ImpermeableBC()),
)

# A prepared problem's type is large and differs between decks, so the
# helpers taking one do not specialize on it.

# The states of a prepared problem of the four-component wood: its start, a
# mixed reacting state, a hot one, and trial states that move gas: negative
# gas inventories beside positive solids, near vacuum, and the mixed state
# with the cell of the first face of `tag` emptied (its masses minus a
# thousandth of the mixed ones).
function _states(@nospecialize(cp), tag)
    L = cp.def.layout
    n = n_cells(L)
    s = cp.def.setup
    V = s.reference.volume
    NC = n_components(L)
    cell(T, ξ) = begin
        u = copy(cp.u0)
        for i = 1:n
            m = ntuple(j -> ξ(i)[j] * V[i], NC)
            for j in eachindex(m)
                u[mass_index(L, i, j)] = m[j]
            end
            u[energy_index(L, i)] = energy_state_value(energy_state(L), s, T(i), m, i)
        end
        u
    end
    Tm(i) = 500.0 + 300.0 * ((i * 7) % n) / n
    ξm(i) = (
        450.0 * (0.4 + 0.5((i * 3) % n) / n),
        20.0 + 60.0i / n,
        0.3 + 0.2((i * 5) % n) / n,
        0.6 - 0.3i / n,
    )
    mixed = cell(Tm, ξm)
    negative = cell(
        Tm,
        i -> begin
            x = ξm(i)
            (
                x[1],
                x[2],
                i % 3 == 0 ? -0.6x[3] : x[3],
                i % 3 == 1 && i > 1 ? -0.4x[4] : x[4],
            )
        end,
    )
    vacuum = cell(Tm, i -> begin
        x = ξm(i)
        (x[1], x[2], 1e-12x[3], 1e-12x[4])
    end)
    topo = s.topology
    e = topo.faces[first(boundary_faces(topo, tag))].cells[1]
    emptied = copy(mixed)
    for j = 1:NC
        emptied[mass_index(L, e, j)] = -1e-3 * mixed[mass_index(L, e, j)]
    end
    return (;
        start = copy(cp.u0),
        mixed,
        hot = cell(i -> 750.0 + 10.0 * (i % 4), ξm),
        negative,
        vacuum,
        emptied,
    )
end

# The state `u` with the nodes whose height `moves` accepts (by default every node
# off the bottom) moved along their columns by up to `by`, each by its own part of
# it.
function _nodes_moved(@nospecialize(cp), u, by; moves = z -> z > 0)
    L = cp.def.layout
    v = copy(u)
    for nd = 1:n_nodes(L)
        z = position_index(L, nd, 2)
        moves(v[z]) && (v[z] += by * sin(3.7nd))
    end
    return v
end

# The residual at `u`, and the derived state and contributions it left.
function _evaluate(@nospecialize(cp), u; t = 0.5)
    du = zeros(state_length(cp.def.layout))
    residual!(du, u, cp.def, t, cp.ws)
    ds, c = buffers(cp.ws, cp.def, Float64)
    return du, ds, c
end

# ============================================================================
# The weights along the material axes at a face
# ============================================================================

# At every face the squares of the parts of its unit normal along the three
# material axes, which sum to one: `frames` a table whose frame at face `f` is
# `P`, the three axes' parts in the plane.
function _weights_at_faces(frames, ds)
    departure, off_unit = 0.0, 0.0
    for f in eachindex(frames.frame)
        P, n = frames.frame[f], ds.geometry.face_normal[f]
        w = axis_weights(frames, ds, f)
        departure = max(departure, maximum(a -> abs(w[a] - dot(P[:, a], n)^2), 1:3))
        off_unit = max(off_unit, abs(sum(w) - 1))
    end
    @test departure <= 1e-14
    @test off_unit <= 1e-14
    return (; departure, off_unit)
end

# A frame turned by `φ` about x, then by `θ` about the depth: no axis lies in
# the plane or across it.
function _tilted_frame(θ, φ)
    about_depth = @SMatrix [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]
    about_x = @SMatrix [1.0 0.0 0.0; 0.0 cos(φ) -sin(φ); 0.0 sin(φ) cos(φ)]
    return about_depth * about_x
end

# On the box of the per-axis wood, whose material axes lie along the mesh's, by
# the table its gas transport holds and by a table of one frame turned out of
# the mesh's axes, where every face's normal has a part along all three; and on
# the annulus, whose frame turns from face to face.
function _axis_weights(energy)
    box = setup(_box(:darcy; oriented = true); use_ale = false, energy_state = energy)
    _, ds, _ = _evaluate(box, _states(box, :top).mixed)
    table = find_kernel(GasTransportKernel, box.def.kernels).frames
    @test table isa FaceFrames
    _weights_at_faces(table, ds)
    P = _tilted_frame(0.4, 0.7)[SOneTo(2), :]
    turned = FaceFrames(fill(P, length(table.frame)), table.axes)
    _weights_at_faces(turned, ds)
    @test all(f -> minimum(axis_weights(turned, ds, f)) > 0.05, eachindex(turned.frame))
    annulus = setup(_annulus(:darcy); use_ale = false, energy_state = energy)
    _, ds, _ = _evaluate(annulus, _states(annulus, :outer).mixed)
    _weights_at_faces(find_kernel(GasTransportKernel, annulus.def.kernels).frames, ds)
end

@testset "the weights along the material axes are the squares of the normal's parts and sum to one: $energy form" for energy in
                                                                                                                      _FORMS

    _axis_weights(energy)
end

# ============================================================================
# The coloured Jacobian of the gas decks
# ============================================================================

# The decks, each with the tag whose first face's cell the emptied state
# empties, the reach of its pattern and its colours: every deck but the
# sheared box is K-orthogonal at every face. The boxes and the meridian
# section take the tiling of their lattice, five cells' blocks; the sheared
# box's four rows hold 12 of the 13 cells within two faces, the hexahedra's
# largest row 5 of the 7 cells within one, and the annulus's 24 rings break
# the tiling across its seam: those take the greedy colours.
const _CONTAINMENT_DECKS = (
    ("an open-sided box", _box, :top, 1, 25),
    ("the open-sided box sheared by 0.5°", m -> _box(m; shear = 0.5), :top, 2, 60),
    ("a meridian section from the axis", _meridian, :top, 1, 25),
    ("a box of hexahedra", _hexa, :top, 1, 39),
    ("the open-sided box of the per-axis wood", m -> _box(m; oriented = true), :top, 1, 25),
    (
        "an annulus of the per-axis wood with rings about its centre",
        _annulus,
        :outer,
        1,
        35,
    ),
)

# At the state `u` the pattern holds every entry of the dense forward-mode
# Jacobian and the coloured Jacobian equals it to `rtol` of an entry or of its
# row's largest; on a moving mesh the columns of the positions the closure holds
# are left out, which the coloured one stores as zeros.
function _containment_state(@nospecialize(cp), state, u; rtol = 1e-10)
    missed, worst = 0, 0.0
    @testset "$state" begin
        Jd = dense_jacobian(cp.def, cp.ws, u, 0.5)
        # Every stored entry starts off zero, so that one the passes leave
        # unwritten shows.
        prototype = jac_prototype(cp.jacobian)
        fill!(nonzeros(prototype), 1.0)
        J = Matrix(jacobian!(prototype, cp.jacobian, u, 0.5))
        @test all(isfinite, Jd)
        Jd = without_held_columns(Jd, cp, u, 0.5; J)
        missed = length(missing_entries(Jd, cp.jacobian.pattern))
        same = compare_entries(J, Jd; rtol)
        @test missed == 0
        @test same.passed
        worst = rtol * same.worst_ratio
    end
    return (; missed, worst)
end

# On a fixed mesh of more than one dimension whose faces are K-orthogonal the
# conduction is two-point and the cell rows reach their face neighbours alone:
# the pattern is the one of reach 1. Elsewhere they reach the cells within two
# faces (the cross parts of conduction read the neighbours' gradients): the
# pattern of reach 2. The two differ.
function _containment(name, build, tag, reach, colours, model, energy)
    figures = (missed = 0, worst = 0.0)
    @testset "$name, $model, $energy form" begin
        cp = setup(build(model); use_ale = false, energy_state = energy)
        L, topo = cp.def.layout, cp.def.setup.topology
        pattern(r) = jacobian_pattern(L, topo; closure = cp.def.closure, reach = r)
        @test cp.jacobian.pattern == pattern(reach)
        @test cp.jacobian.pattern != pattern(3 - reach)
        @test cp.jacobian.n_colors == colours
        two_point = reach == 1
        conduction = find_kernel(ConductionKernel, cp.def.kernels)
        @test (conduction isa ConductionKernel{<:TwoPoint}) == two_point
        boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
        @test (boundary.frames isa TwoPoint) == two_point
        for (state, u) in pairs(_states(cp, tag))
            r = _containment_state(cp, state, u)
            figures = (
                missed = max(figures.missed, r.missed),
                worst = max(figures.worst, r.worst),
            )
        end
    end
    return figures
end

@testset "the coloured Jacobian of a gas deck equals the dense one: $name" for (
        name,
        build,
        tag,
        reach,
        colours,
    ) in _CONTAINMENT_DECKS

    for model in _MODELS, energy in _FORMS
        _containment(name, build, tag, reach, colours, model, energy)
    end
end

# States a Newton iterate may reach and no solution does, on a moving lattice of
# 5 × 5 nodes, the multipliers a smooth nonzero field so that the nodes have
# velocities: the edge of a face or the line between two cells' centres, which a
# face's flux and the material's frame there are formed from, shrinks to nothing
# or turns over. On a `meridian` section also a cell whose outer edge lies on the
# axis and a node at a negative radius.
function _trial_states(@nospecialize(cp), meridian)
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
        "a cell of the second row emptied" => emptied,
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

# The states of a moving gas deck: those of the fixed one, the multipliers of the
# mixed and of the hot one consistent with their strain rates; the same two with
# their nodes off the bottom moved along their columns by up to a twentieth of a
# cell, which tilts the rows; and the trial states.
function _moving_states(@nospecialize(cp), meridian)
    given = _states(cp, :top)
    consistent(u) = consistent_state!(copy(u), cp.def, cp.ws, 0.5)
    tilted(u) = consistent(_nodes_moved(cp, u, 0.05 * 0.01 / 4))
    return [
        "the start" => given.start,
        "a mixed state" => consistent(given.mixed),
        "a hot state" => consistent(given.hot),
        "a mixed state on tilted rows" => tilted(given.mixed),
        "a hot state on tilted rows" => tilted(given.hot),
        "negative gas inventories" => given.negative,
        "near vacuum" => given.vacuum,
        "a cell of the top emptied" => given.emptied,
        _trial_states(cp, meridian)...,
    ]
end

# The decks on 4 × 4 cells: whether each is a meridian section, and whether its
# gas transport and its conduction read the material's frames convected with the
# mesh.
const _MOVING_DECKS = (
    ("an open-sided box", m -> _box(m; cells = (4, 4)), false, false, false),
    ("a meridian section from the axis", m -> _meridian(m; layers = 4), true, false, false),
    (
        "the open-sided box of the per-axis wood",
        m -> _box(m; cells = (4, 4), oriented = true),
        false,
        true,
        true,
    ),
    (
        "the open-sided box of the per-axis wood of one conductivity",
        m -> _box(m; cells = (4, 4), oriented = true, one_conductivity = true),
        false,
        true,
        false,
    ),
    (
        "a meridian section of the per-axis wood with rings about its axis",
        m -> _meridian(m; layers = 4, oriented = true),
        true,
        true,
        true,
    ),
)

# On a mesh the column closure moves a face's flux and its frame read the nodes of
# its two cells. At every state the residual is finite, and so is the frame of every
# face in the derived state's buffer, the faces on the axis of a meridian section
# included, which no flux reads. One state has no residual under the dusty-gas law:
# the folded cells stand side by side at the floor of their volumes, their gas at
# 1e25 Pa, and no pressure between them is resolved. The residual refuses it, and a
# solve rejects the step that met it.
function _moving_containment(build, meridian, gas, conduction, model, energy)
    figures = (missed = 0, worst = 0.0, states = 0)
    @testset "$model, $energy form" begin
        cp = _set_up(build(model), energy, true)
        frames(K) = find_kernel(K, cp.def.kernels).frames
        @test frames(GasTransportKernel) isa (gas ? ConvectedFrames : Nothing)
        @test frames(ConductionKernel) isa (conduction ? ConvectedFrames : Nothing)
        for (state, u) in _moving_states(cp, meridian)
            if model === :dusty && state == "a cell folded onto its neighbour"
                @test_throws TransportFailure _evaluate(cp, u)
                continue
            end
            r = _containment_state(cp, state, u; rtol = 1e-12)
            du, ds, _ = _evaluate(cp, u)
            @test all(isfinite, du)
            @test size(ds.frame, 1) == (gas ? 6 : 0)
            @test all(isfinite, ds.frame)
            figures = (
                missed = max(figures.missed, r.missed),
                worst = max(figures.worst, r.worst),
                states = figures.states + 1,
            )
        end
    end
    return figures
end

# The lumped law's two models share one compiled residual; the dusty-gas law's, another
# to compile on every deck, belongs to the full tier.
@testset "on a moving mesh the coloured Jacobian of a gas deck equals the dense one: $name" for (
        name,
        build,
        meridian,
        gas,
        conduction,
    ) in _MOVING_DECKS

    for model in (_fast() ? (:lumped, :darcy) : _MODELS), energy in _FORMS
        _moving_containment(build, meridian, gas, conduction, model, energy)
    end
end

# ============================================================================
# The energy the gas carries
# ============================================================================

# Partial densities of the gas and the air at pressure `P` and temperature
# `T`, the gas's mole fraction `x`, in a pore fraction `φ`.
_gas_densities(P, T, x, φ) =
    (φ * P * x * 0.06 / (_R * T), φ * P * (1 - x) * 0.029 / (_R * T))

# A 2 cm × 1 cm box of 4 × 3 unequal cells of the inert wood at one
# temperature `T0`, its four sides exchanging gas at `T0` under four kinds of
# condition and four pressures (the left and the bottom high, the right and the
# top low, so that the gas crosses the mesh obliquely), the reservoirs' and the
# pores' compositions all different, every thermal condition adiabatic.
function _isothermal_box(model, T0)
    x = [0.0, 0.003, 0.007, 0.012, 0.02]
    z = [0.0, 0.002, 0.005, 0.01]
    reservoir(P, fractions) = GasReservoir(P = P, T = T0, mole_fractions = fractions)
    mass = (
        left = AmbientGasBC(
            reservoir(1.3e5, (gas = 0.8, air = 0.2));
            film = MassTransferFilm(0.05),
        ),
        bottom = ConvectivePressureBC(
            reservoir(1.4e5, (gas = 0.5, air = 0.5));
            resistance = 1e7,
            flow = :mass,
        ),
        right = AmbientGasBC(reservoir(0.9e5, (air = 1.0,)); film = nothing),
        top = NeumannPressureBC(
            gradient = -5e5,
            T = T0,
            mole_fractions = (gas = 0.1, air = 0.9),
        ),
    )
    thermal = map(_ -> AdiabaticBC(), mass)
    φ = 1 - 450.0 / 1500.0 - 30.0 / 1800.0
    xg(p) = 0.2 + 0.5 * p[1] / 0.02 + 0.2 * p[2] / 0.01
    return PyrolysisProblem(
        mesh = box_mesh(x, z),
        material = _wood(model; reacting = false),
        bc_set = BoundaryConditionSet(; thermal, mass),
        T_initial = p -> T0,
        ξ_initial = [
            p -> 450.0,
            p -> 30.0,
            p -> _gas_densities(1.1e5, T0, xg(p), φ)[1],
            p -> _gas_densities(1.1e5, T0, xg(p), φ)[2],
        ],
        tspan = (0.0, 1.0),
    )
end

# Gas carried at one temperature through every face, in and out, leaves
# every cell's temperature where it is: per cell the temperature rate of the
# energy row (the row itself in the temperature form; in the inventory form
# `(dH/dt − Σⱼ hⱼ(Tᵢ) dmⱼ/dt)/Cᵢ`) is a rounding of the rate the advected
# enthalpy alone would give, `Σ_f Σⱼ |A_f F_{j,f} hⱼ(Tᵢ)| / Cᵢ` over the
# cell's faces, `Cᵢ = Σⱼ mᵢⱼ c_{p,j}` its heat capacity. At the start and with
# the gas masses perturbed at the same temperature; on a `moving` mesh also with
# the nodes between the bottom and the top moved along their columns by up to
# 0.2 mm, which changes the cells' volumes and pressures and no temperature.
function _isothermal(model, energy; moving = false)
    T0 = 400.0
    worst, flux = 0.0, 0.0
    @testset "$model, $energy form" begin
        cp = _set_up(_isothermal_box(model, T0), energy, moving)
        L, topo = cp.def.layout, cp.def.setup.topology
        n, NC = n_cells(L), n_components(L)
        perturbed = copy(cp.u0)
        for i = 1:n
            for j = 3:4
                perturbed[mass_index(L, i, j)] *= 1 + 0.3 * sin(3i + j)
            end
            m = ntuple(j -> perturbed[mass_index(L, i, j)], NC)
            perturbed[energy_index(L, i)] =
                energy_state_value(energy_state(L), cp.def.setup, T0, m, i)
        end
        states = [cp.u0, perturbed]
        moving && append!(
            states,
            [_nodes_moved(cp, u, 2e-4; moves = z -> 0 < z < 0.01) for u in states],
        )
        for u in states
            du, ds, c = _evaluate(cp, u)
            g = ds.geometry
            scale = zeros(n)
            for f = 1:n_faces(topo), i in topo.faces[f].cells
                i == 0 && continue
                for j = 1:NC
                    scale[i] += abs(g.face_area[f] * c.F_mass[j, f] * ds.h[j, i])
                end
            end
            rate =
                energy === :temperature ? [du[energy_index(L, i)] for i = 1:n] :
                [
                    (
                        du[energy_index(L, i)] -
                        sum(ds.h[j, i] * du[mass_index(L, i, j)] for j = 1:NC)
                    ) / ds.cp_sum[i] for i = 1:n
                ]
            ratio = [abs(rate[i]) / (scale[i] / ds.cp_sum[i]) for i = 1:n]
            @test all(>(0), scale)
            @test maximum(ratio) <= 1e-12
            worst = max(worst, maximum(ratio))
            for f = 1:n_faces(topo)
                topo.faces[f].cells[2] == 0 && continue
                flux = max(flux, maximum(abs, c.F_mass[3:4, f]))
            end
        end
    end
    return (; worst, flux)
end

@testset "gas carried at one temperature leaves every cell's temperature unchanged" begin
    for model in _MODELS, energy in _FORMS
        _isothermal(model, energy)
    end
end

@testset "on a moving mesh gas carried at one temperature leaves every cell's temperature unchanged" begin
    for model in _MODELS, energy in _FORMS
        _isothermal(model, energy; moving = true)
    end
end

# A box of 5 × 4 unequal cells, the temperature linear in position, the gas
# moving below the upwinding switch's threshold (the right side in direct
# contact with a reservoir, the others closed, the gas masses perturbed):
# the gas kernel's energy flux through every interior face is
# `Σⱼ Fⱼ hⱼ(T(x_f))`, `T(x_f)` the field at the face centre, which on these
# faces lies on the line of the cell centres.
const _GRADIENT = SVector(3.0e3, -7.0e3)
_linear_T(x) = 600.0 + dot(_GRADIENT, SVector(x[1], x[2]))
_unequal_x() = cumsum([0.0, 6e-3, 4e-3, 9e-3, 5e-3, 8e-3])
_unequal_z() = cumsum([0.0, 2e-3, 3e-3, 1.5e-3, 2.5e-3])

function _face_temperature(model)
    worst, faces = 0.0, 0
    @testset "$model" begin
        closed = ImpermeableBC()
        problem = _problem(
            box_mesh(_unequal_x(), _unequal_z()),
            _wood(model),
            (
                top = AdiabaticBC(),
                bottom = AdiabaticBC(),
                left = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
            (top = closed, bottom = closed, left = closed, right = _direct());
            coord = x -> x[2],
        )
        cp = setup(problem; use_ale = false, energy_state = :temperature)
        L, topo = cp.def.layout, cp.def.setup.topology
        g0 = cp.ws.derived.geometry
        u = copy(cp.u0)
        for i = 1:n_cells(L)
            x = g0.cell_center[i]
            u[energy_index(L, i)] = _linear_T(x)
            u[mass_index(L, i, 3)] *= 1 + 0.02 * sin(300x[1])
            u[mass_index(L, i, 4)] *= 1 + 0.02 * cos(400x[2])
        end
        _, ds, _ = _evaluate(cp, u; t = 0.0)
        g = ds.geometry
        kernel = find_kernel(GasTransportKernel, cp.def.kernels)
        NC = n_components(L)
        c = Contributions{Float64}(NC, 1, n_cells(L), n_faces(topo), n_nodes(topo), 2)
        contribute!(c, kernel, ds, topo, cp.def.setup.material, 0.0)
        for f = 1:n_faces(topo)
            topo.faces[f].cells[2] == 0 && continue
            @test face_peclet(kernel, ds, topo, f).diffusion == 0
            h = component_enthalpies(kernel.laws, _linear_T(g.face_center[f]))
            s = sum(abs(c.F_mass[j, f] * h[j]) for j = 1:NC)
            @test s > 0
            r = abs(c.F_energy[f] - sum(c.F_mass[j, f] * h[j] for j = 1:NC)) / s
            @test r <= 1e-12
            worst = max(worst, r)
            faces += 1
        end
        @test faces == 31
    end
    return (; worst, faces)
end

@testset "the gas carries its enthalpies at the temperature of the face's centre" begin
    foreach(_face_temperature, _MODELS)
end

# ============================================================================
# Conservation at residual level
# ============================================================================

# The open-sided box's balances at a state: for every component the cell mass
# rows sum to the reaction source less the boundary outflow `Σ_f F_j A_f`
# (every boundary face's normal points out of its cell); in the inventory
# form the energy rows sum to the energy sources, the reaction heat carried
# as `Σⱼ S_{mass,j} hⱼ`, less the boundary energy flux. The areas are those of
# the state's own geometry. Each defect relative to the magnitudes of the terms,
# the sources' and every face's flux times its area, `join`ed: their sum, or
# under `max` the largest of them.
function _balance_defects(@nospecialize(cp), du, ds, c; join = +)
    L, topo = cp.def.layout, cp.def.setup.topology
    g = ds.geometry
    n, NC = n_cells(L), n_components(L)
    defects = Float64[]
    for j = 1:NC
        rows = sum(du[mass_index(L, i, j)] for i = 1:n)
        source = sum(c.S_mass[j, i] for i = 1:n)
        scale = mapreduce(i -> abs(c.S_mass[j, i]), join, 1:n)
        outflow = 0.0
        for f = 1:n_faces(topo)
            FA = c.F_mass[j, f] * g.face_area[f]
            scale = join(scale, abs(FA))
            topo.faces[f].cells[2] == 0 && (outflow += FA)
        end
        push!(defects, scale == 0 ? abs(rows) : abs(rows - (source - outflow)) / scale)
    end
    if energy_state(L) isa EnthalpyState
        rows = sum(du[energy_index(L, i)] for i = 1:n)
        source =
            sum(c.S_energy[i] + sum(c.S_mass[j, i] * ds.h[j, i] for j = 1:NC) for i = 1:n)
        scale = mapreduce(join, 1:n) do i
            join(
                abs(c.S_energy[i]),
                mapreduce(j -> abs(c.S_mass[j, i] * ds.h[j, i]), join, 1:NC),
            )
        end
        outflow = 0.0
        for f = 1:n_faces(topo)
            q = c.F_energy[f] * g.face_area[f]
            scale = join(scale, abs(q))
            topo.faces[f].cells[2] == 0 && (outflow += q)
        end
        push!(defects, abs(rows - (source - outflow)) / scale)
    end
    return defects
end

# At the start and at reacting states; the gas crosses the top and both
# sides, or, the box `sealed`, no side. `oriented`: the box of the per-axis wood,
# each face's coefficients taken along its normal. On a `moving` mesh each state
# also with its nodes off the bottom moved along their columns by up to a
# twentieth of a cell, so that the areas of the open sides' faces are those of the
# state and not the start's, and the defects relative to the largest term.
function _conservation(model, energy; oriented = false, sealed = false, moving = false)
    worst, crossing = 0.0, 0
    @testset "$model, $energy form" begin
        cp = _set_up(_box(model; oriented, sealed), energy, moving)
        topo = cp.def.setup.topology
        frames = find_kernel(GasTransportKernel, cp.def.kernels).frames
        moving && @test frames isa (oriented ? ConvectedFrames : Nothing)
        given = _states(cp, :top)
        states = [given.start, given.mixed, given.hot]
        moving && append!(states, [_nodes_moved(cp, u, 0.05 * 0.01 / 4) for u in states])
        for u in states
            du, ds, c = _evaluate(cp, u)
            @test sum(abs, c.S_mass) > 0
            open = count(
                f -> topo.faces[f].cells[2] == 0 && any(!iszero, c.F_mass[:, f]),
                1:n_faces(topo),
            )
            @test open == (sealed ? 0 : 14)
            defects = _balance_defects(cp, du, ds, c; join = moving ? max : +)
            @test length(defects) == n_components(cp.def.layout) + (energy === :enthalpy)
            @test maximum(defects) <= 1e-12
            worst = max(worst, maximum(defects))
            crossing = max(crossing, open)
        end
    end
    return (; worst, crossing)
end

@testset "the rows conserve every component and the energy through open sides" begin
    for model in _MODELS, energy in _FORMS
        _conservation(model, energy)
    end
end

@testset "the rows conserve every component and the energy through open sides, per axis" begin
    for model in _MODELS, energy in _FORMS
        _conservation(model, energy; oriented = true)
    end
end

@testset "on a moving mesh the rows conserve every component and the energy: $name" for (
    name,
    options,
) in (
    ("sealed", (; sealed = true)),
    ("open sides", (;)),
    ("open sides, per axis", (; oriented = true)),
)

    for model in _MODELS, energy in _FORMS
        _conservation(model, energy; options..., moving = true)
    end
end

# ============================================================================
# Gas boundaries per tag
# ============================================================================

# A 4 cm × 1 cm box of 4 × 3 cells, the top heated, the sides convective, the
# bottom adiabatic; every tag impermeable but those `mass` names.
const _TAG_THERMAL =
    (top = _heated(), bottom = AdiabaticBC(), left = _side(), right = _side())
_tag_mass(mass) = (;
    top = ImpermeableBC(),
    bottom = ImpermeableBC(),
    left = ImpermeableBC(),
    right = ImpermeableBC(),
    mass...,
)
_tag_box(model, mass; energy = :temperature) = setup(
    _problem(
        box_mesh(
            collect(range(0.0, 0.04; length = 5)),
            collect(range(0.0, 0.01; length = 4)),
        ),
        _wood(model),
        _TAG_THERMAL,
        _tag_mass(mass),
    );
    use_ale = false,
    energy_state = energy,
)
# The contributions of the residual at the mixed reacting state, a copy.
function _at_mixed(@nospecialize(cp))
    _, ds, c = _evaluate(cp, _states(cp, :top).mixed)
    return ds, deepcopy(c)
end

_pressure_along(x, t) = 0.95e5 + 4e5 * x[1]

# A reservoir pressure varying along :top: each face's surface pressure, the
# sum of its partial pressures, is the function at the face's centre, in
# direct contact and through the analogy film (isobaric).
function _pressure_at_face(model, film)
    worst = 0.0
    @testset "$model, $(film ? "through the analogy film" : "in direct contact")" begin
        reservoir = GasReservoir(
            P = AtFace(_pressure_along),
            T = 300.0,
            mole_fractions = (air = 1.0,),
        )
        bc = film ? AmbientGasBC(reservoir) : AmbientGasBC(reservoir; film = nothing)
        cp = _tag_box(model, (top = bc,))
        ds, c = _at_mixed(cp)
        for f in boundary_faces(cp.def.setup.topology, :top)
            want = _pressure_along(ds.geometry.face_center[f], 0.5)
            r = abs(sum(c.p_surface[:, f]) - want) / want
            @test r <= 1e-12
            worst = max(worst, r)
        end
    end
    return worst
end

@testset "a reservoir pressure along a tag holds its value at each face" begin
    for model in _MODELS, film in (false, true)
        _pressure_at_face(model, film)
    end
end

# The corner cell between :top and :left with the two faces under different
# reservoirs (air through the analogy film on top, gas and air in direct
# contact at a higher pressure on the left): each face's species and energy
# fluxes, surface partial pressures and temperature are, in every bit, those
# of the problem that opens that face's tag alone.
_reservoir_top() =
    AmbientGasBC(GasReservoir(P = 1.0e5, T = 300.0, mole_fractions = (air = 1.0,)))
_reservoir_left() = AmbientGasBC(
    GasReservoir(P = 1.15e5, T = 300.0, mole_fractions = (gas = 0.4, air = 0.6));
    film = nothing,
)
_face_record(c, f) =
    (copy(c.F_mass[:, f]), c.F_energy[f], copy(c.p_surface[:, f]), c.T_face[f])

function _corner(model, energy)
    @testset "$model, $energy form" begin
        both = _tag_box(model, (top = _reservoir_top(), left = _reservoir_left()); energy)
        topo = both.def.setup.topology
        top, left = boundary_faces(topo, :top), boundary_faces(topo, :left)
        corner = only(
            intersect(
                [topo.faces[f].cells[1] for f in top],
                [topo.faces[f].cells[1] for f in left],
            ),
        )
        f_top = only(f for f in top if topo.faces[f].cells[1] == corner)
        f_left = only(f for f in left if topo.faces[f].cells[1] == corner)
        _, c = _at_mixed(both)
        _, c_top = _at_mixed(_tag_box(model, (top = _reservoir_top(),); energy))
        _, c_left = _at_mixed(_tag_box(model, (left = _reservoir_left(),); energy))
        @test any(!iszero, c.F_mass[:, f_top])
        @test any(!iszero, c.F_mass[:, f_left])
        @test _face_record(c, f_top) == _face_record(c_top, f_top)
        @test _face_record(c, f_left) == _face_record(c_left, f_left)
    end
end

@testset "each face of a corner cell exchanges under its own condition" begin
    for model in _MODELS, energy in _FORMS
        _corner(model, energy)
    end
end

# A film conductance varying along :top: each face's fluxes are, in every
# bit, those of the problem with that face's conductance as a constant.
_conductance_along(x, t) = 0.005 + 0.5 * x[1]
function _conductance_at_face(model)
    @testset "$model" begin
        reservoir = _air(P = 1.0e5)
        bc = AmbientGasBC(reservoir; film = MassTransferFilm(AtFace(_conductance_along)))
        cp = _tag_box(model, (top = bc,))
        ds, c = _at_mixed(cp)
        for f in boundary_faces(cp.def.setup.topology, :top)
            g_f = _conductance_along(ds.geometry.face_center[f], 0.5)
            single = _tag_box(
                model,
                (top = AmbientGasBC(reservoir; film = MassTransferFilm(g_f)),),
            )
            _, c_f = _at_mixed(single)
            @test any(!iszero, c.F_mass[:, f])
            @test c.F_mass[:, f] == c_f.F_mass[:, f]
            @test c.F_energy[f] == c_f.F_energy[f]
        end
    end
end

@testset "a film conductance along a tag holds its value at each face" begin
    foreach(_conductance_at_face, _MODELS)
end

# A slab with one gas, the pooling film's convective condition on the tag
# `tag` (in direct contact with a reservoir of its gas), the others convective
# and closed.
function _pooled(mesh, tags, tag)
    material = Material(
        name = :slab,
        components = (
            SolidComponent(
                :solid;
                ρ_intrinsic = 1200.0,
                ρ = 1000.0,
                c = 1500.0,
                k = 0.2,
                ε = 0.9,
                λ = 1e-5,
            ),
            GaseousComponent(:gas, M = 0.05, c = 1500.0, k = 0.03),
        ),
        reactions = (),
        gas_transport = LumpedTransfer(),
    )
    reservoir = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (gas = 1.0,))
    pooled =
        HeatFluxBC(50e3) + ConvectiveBC(
            h = 15.0,
            T_inf = 300.0,
            blowing = PoolingFilm(NITROGEN; diffusion_volume = (gas = 60.0,)),
        )
    thermal = (;
        (
            t => (t === tag ? pooled : ConvectiveBC(h = 15.0, T_inf = 300.0)) for t in tags
        )...
    )
    mass = (;
        (
            t =>
                (t === tag ? AmbientGasBC(reservoir; film = nothing) : ImpermeableBC())
            for t in tags
        )...
    )
    return PyrolysisProblem(
        mesh = mesh,
        material = material,
        bc_set = BoundaryConditionSet(; thermal, mass),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 1000.0, x -> 0.3 * 101325.0 * 0.050 / (_R * 300.0)],
        tspan = (0.0, 2.0),
    )
end

# `setup` accepts the pooling film on the tag `tag` of `mesh`.
function _pooling_accepted(name, mesh, tags, tag)
    @testset "$name :$tag sets up" begin
        @test setup(_pooled(mesh, tags, tag); use_ale = false) isa PreparedProblem
    end
end

# `setup` refuses the pooling film on the tag `tag` of `mesh`, naming it.
function _pooling_refused(name, mesh, tags, tag)
    @testset "$name :$tag is refused by name" begin
        @test_throws "the pooling film of :$tag is the model of an apparatus's upward sample face" setup(
            _pooled(mesh, tags, tag);
            use_ale = false,
        )
    end
end

# The pooling film is the model of an apparatus's upward sample face: on a
# mesh of more than one dimension it sets up on a tag whose faces all look
# along the last coordinate, and `setup` refuses it by name elsewhere, on the
# curved tags of a sector centred on the vertical among them; on a line it
# sets up on either end.
@testset "the pooling film applies on a face that looks along the last coordinate" begin
    box = box_mesh(
        collect(range(0.0, 0.02; length = 5)),
        collect(range(0.0, 0.005; length = 5)),
    )
    sides = (:top, :bottom, :left, :right)
    _pooling_accepted("a box's", box, sides, :top)
    for tag in (:left, :bottom)
        _pooling_refused("a box's", box, sides, tag)
    end
    sector = sector_mesh(
        collect(range(0.01, 0.02; length = 4)),
        collect(range(π / 3, 2π / 3; length = 5)),
    )
    for tag in (:outer, :inner)
        _pooling_refused("a sector's curved", sector, (:inner, :outer, :start, :stop), tag)
    end
    for tag in (:top, :bottom)
        _pooling_accepted("a line's", uniform_mesh(0.005, 6), (:top, :bottom), tag)
    end
end

# On a moving mesh of two dimensions the top turns with its nodes, so `setup`
# refuses the pooling film by name on the tag it sets up on where the mesh is fixed.
@testset "a pooling film is refused on a moving mesh of two dimensions" begin
    box = box_mesh(
        collect(range(0.0, 0.02; length = 5)),
        collect(range(0.0, 0.005; length = 5)),
    )
    problem = _pooled(box, (:top, :bottom, :left, :right), :top)
    refusal = try
        setup(problem; _MOVING...)
        nothing
    catch e
        e
    end
    @test refusal isa ArgumentError
    @test occursin(
        "a pooling film on a moving mesh is a line's: the mesh has 2 dimensions",
        sprint(show, refusal),
    )
end

# ============================================================================
# The cross part at gas-exchanging faces of skewed cells
# ============================================================================

_sheared(shear) = p -> SVector(p[1] + tand(shear) * p[2], p[2])

# The box of 5 × 4 unequal cells sheared by `shear` degrees, the inert wood
# of one conductivity at a uniform composition, the temperature linear in
# position; every tag held at the field's own values and exchanging gas with
# a reservoir at those temperatures in direct contact.
function _held_box(shear)
    held = DirichletThermalBC(AtFace((x, t) -> _linear_T(x)))
    reservoir = AmbientGasBC(
        GasReservoir(
            P = 1.05e5,
            T = AtFace((x, t) -> _linear_T(x)),
            mole_fractions = (gas = 0.3, air = 0.7),
        );
        film = nothing,
    )
    return PyrolysisProblem(
        mesh = box_mesh(_unequal_x(), _unequal_z(); transform = _sheared(shear)),
        material = _inert_wood(0.2),
        bc_set = BoundaryConditionSet(
            thermal = (top = held, bottom = held, left = held, right = held),
            mass = (
                top = reservoir,
                bottom = reservoir,
                left = reservoir,
                right = reservoir,
            ),
        ),
        T_initial = _linear_T,
        ξ_initial = [x -> 500.0, x -> 0.05, x -> 0.3],
        tspan = (0.0, 1.0),
    )
end

# The flux conducted from each face into its cell, as the residual's thermal
# boundary forms it and as it reports it, is `n·K G` of the field's gradient
# `G`: the cross part of the skewed cell's flux is there. Relative to the
# largest of these fluxes.
function _held_cross(shear)
    worst = 0.0
    @testset "sheared by $(shear)°" begin
        cp = setup(_held_box(shear); use_ale = false)
        _, ds, c = _evaluate(cp, cp.u0; t = 0.0)
        topo, g = cp.def.setup.topology, ds.geometry
        tb = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
        faces = [f for f = 1:n_faces(topo) if topo.faces[f].cells[2] == 0]
        exact = [
            ds.k_physical[topo.faces[f].cells[1]] * dot(g.face_normal[f], _GRADIENT) for
            f in faces
        ]
        scale = maximum(abs, exact)
        solved = [tb.states[f].q_conducted for f in faces]
        reported = [conducted_flux(tb, c, ds, topo, f) for f in faces]
        @test all(f -> any(!iszero, c.F_mass[:, f]), faces)
        @test maximum(abs, solved .- exact) / scale <= 1e-11
        @test maximum(abs, reported .- exact) / scale <= 1e-11
        worst = max(maximum(abs, solved .- exact), maximum(abs, reported .- exact)) / scale
    end
    return worst
end

# A box of 6 × 4 cells sheared by 0.9°, the inert wood of one conductivity at
# a uniform composition, the temperature linear in position; its adiabatic
# top lets out a prescribed flux of the gas, :left is convective, the other
# tags adiabatic and every tag but the top impermeable.
const _OUTFLOW_GRADIENT = SVector(1e4, 0.0)
function _outflow_box()
    x = collect(range(0.0, 0.04; length = 7))
    z = collect(range(0.0, 0.01; length = 5))
    return PyrolysisProblem(
        mesh = box_mesh(x, z; transform = _sheared(0.9)),
        material = _inert_wood(0.15),
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), left = ConvectiveBC(h = 10.0, T_inf = 900.0)),
            mass = (top = MassFluxBC(fluxes = (gas = 0.02,)),),
        ),
        T_initial = x -> 500.0 + dot(_OUTFLOW_GRADIENT, x),
        ξ_initial = [x -> 500.0, x -> 0.8, x -> 0.4],
        tspan = (0.0, 1.0),
    )
end

# The adiabatic top conducts nothing into its cells, and the outflow carries
# `Σⱼ Fⱼ hⱼ(T_s)` at the face temperature through which the cell conducts
# nothing, `T_s = T_i − χ d/k`: `χ = t·G` the cross part of the flux, with
# `t = k n − k (x_f − x_i)/d`, `d` the centre's distance to the face along its
# normal `n` and `k` the cell's conductivity. The energy relative to
# `Σⱼ |Fⱼ hⱼ(T_s)|`.
function _adiabatic_outflow(energy)
    figures = (conducted = 0.0, energy = 0.0)
    @testset "$energy form" begin
        cp = setup(_outflow_box(); use_ale = false, energy_state = energy)
        _, ds, c = _evaluate(cp, cp.u0)
        topo, g = cp.def.setup.topology, ds.geometry
        tb = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
        laws = cp.def.setup.laws
        NC = n_components(cp.def.layout)
        for f in boundary_faces(topo, :top)
            i = topo.faces[f].cells[1]
            n = g.face_normal[f]
            r = g.face_center[f] - g.cell_center[i]
            d = dot(r, n)
            k = ds.k_physical[i]
            χ = dot(k * n - k * r / d, _OUTFLOW_GRADIENT)
            h = component_enthalpies(laws, ds.T[i] - χ * d / k)
            carried = sum(c.F_mass[j, f] * h[j] for j = 1:NC)
            scale = sum(abs(c.F_mass[j, f] * h[j]) for j = 1:NC)
            q = abs(conducted_flux(tb, c, ds, topo, f))
            e = abs(c.F_energy[f] - carried) / scale
            @test c.F_mass[2, f] == 0.02
            @test abs(χ) > 1
            @test q <= 1e-9
            @test e <= 1e-12
            figures =
                (conducted = max(figures.conducted, q), energy = max(figures.energy, e))
        end
    end
    return figures
end

@testset "the flux conducted through a gas-exchanging face of a skewed cell is n·K G" begin
    foreach(_held_cross, (0.5, 0.9))
end

@testset "an adiabatic face letting gas out carries it at the face's temperature" begin
    foreach(_adiabatic_outflow, _FORMS)
end

# ============================================================================
# The cross part at held gas-exchanging faces under the material's frames
# ============================================================================

# The box of 5 × 4 unequal cells sheared by `shear` degrees, an inert wood of
# conductivities 0.36, 0.15 and 0.12 W/(m·K) along its axes, the first axis
# along x and the second along z, so that the conduction holds a table of the
# faces under a prescribed temperature; every cell at 600 K, every tag held at
# the linear field and exchanging gas with a reservoir at the field's
# temperatures in direct contact.
function _held_frames_box(shear)
    held = _held_box(shear)
    return PyrolysisProblem(;
        mesh = held.mesh,
        material = _inert_wood(PerAxis(0.36, 0.15, 0.12)),
        bc_set = held.bc_set,
        T_initial = x -> 600.0,
        ξ_initial = [x -> 500.0, x -> 0.05, x -> 0.3],
        tspan = (0.0, 1.0),
        orientation = grain_along(1; radial = 2),
    )
end

# The flux conducted from each face into its cell, as the gas patch solves it
# and as the thermal boundary reports it under the face's bound condition, is `k_n (T(x_f) − Tᵢ)/d + t·∇ₜT`:
# `K = diag(k₁, k₂)` the cell's tensor in the frame the deck defines, `n` the
# outward normal, `k_n = n·K n`, `d = (x_f − xᵢ)·n`, `t = K n − k_n (x_f − xᵢ)/d`
# and `∇ₜT` the tangential part of the prescribed field's gradient. Relative to
# the largest of these fluxes.
function _held_frames_cross(shear)
    worst = 0.0
    @testset "sheared by $(shear)°" begin
        cp = setup(_held_frames_box(shear); use_ale = false)
        _, ds, c = _evaluate(cp, cp.u0; t = 0.0)
        topo, g = cp.def.setup.topology, ds.geometry
        tb = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
        @test tb.frames isa FaceFrames
        @test tb.frames.held !== nothing
        faces = [f for f = 1:n_faces(topo) if topo.faces[f].cells[2] == 0]
        exact = map(faces) do f
            i = topo.faces[f].cells[1]
            n = g.face_normal[f]
            r = g.face_center[f] - g.cell_center[i]
            d = dot(r, n)
            @test d > 0
            k = axis_conductivities(tb.frames, ds, i)
            Kn = SVector(k[1] * n[1], k[2] * n[2])
            k_n = dot(n, Kn)
            tangential = _GRADIENT - dot(n, _GRADIENT) * n
            k_n * (_linear_T(g.face_center[f]) - ds.T[i]) / d +
            dot(Kn - k_n * r / d, tangential)
        end
        scale = maximum(abs, exact)
        solved = [tb.states[f].q_conducted for f in faces]
        reported = map(faces) do f
            bc = boundary_condition(tb, topo.faces[f].tag)
            conducted_flux(tb, bound_condition(tb, bc, ds, f, 0.0), c, ds, topo, f)
        end
        @test all(f -> any(!iszero, c.F_mass[:, f]), faces)
        @test maximum(abs, solved .- exact) / scale <= 1e-11
        @test maximum(abs, reported .- exact) / scale <= 1e-11
        worst = max(maximum(abs, solved .- exact), maximum(abs, reported .- exact)) / scale
    end
    return worst
end

@testset "a held face exchanging gas reads the prescribed field's tangential gradient under frames" begin
    foreach(_held_frames_cross, (0.5, 0.9))
end
