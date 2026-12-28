using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Logging
using LinearAlgebra: dot, normalize
using Pyrolysis.Closures: EquidistributionCorrection
using Pyrolysis.Kernels:
    ConductionKernel,
    ConvectedFrames,
    GasTransportKernel,
    RelativeFluxKernel,
    ThermalBoundaryKernel,
    dropped_conductance,
    exchanging_faces,
    find_kernel,
    _frame
using Pyrolysis.Integration:
    Integration,
    DomainCheck,
    setup,
    DROPPED_CONDUCTANCE_LIMIT,
    ROW_ALTERNATION_LIMIT,
    DiscreteCallback,
    _misalignment_end,
    _tilt_end,
    GAS_ORTHOGONALITY_TOLERANCE,
    integrate
using Pyrolysis.Assembly: ResidualWorkspace, buffers

# Gas transport on a section that the column closure moves, in three parts: states whose
# nodes are placed by hand, the rows' alternation with the stops along a solve, and whole
# solves at the full tier.

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

const _forms = (:temperature, :enthalpy)
const _moving = (; use_ale = true, closure = :column)

# Gas transport on a section that the column closure moves, read at states whose nodes
# are placed by hand: the share of a face's conductance that the two-point flux leaves
# out, against its closed forms on tilted rows, in a material that conducts alike in
# every direction and under a grain convected with the mesh; the stop of a solve on that
# share, at its limit, and where a solve is watched for it; what the gas transport holds
# on such a mesh, the frames that turn with it and no relative flux; and the
# allocations of what the solve reads at every accepted step.

# ============================================================================
# The gas slab
# ============================================================================

# A wood that chars and releases a pyrolysis gas, air in its pores. `k` holds the two
# solids' conductivities. The gas transport coefficients of the wood, whose char is three
# times as conductive in its transfer coefficient and ten times in its permeability, are
# those of the lumped law with a transfer coefficient alone, of the lumped law with Darcy
# flow, or of the dusty-gas law; `λ` and `κ` hold, for each solid, how the coefficient
# spreads over the material's axes.
function _posed_wood(
    model;
    k = ((0.10, 1e-4), 0.08),
    λ = (identity, identity),
    κ = (identity, identity),
)
    λ₀, κ₀, transport = if model === :lumped
        1e-5, 0.0, LumpedTransfer()
    elseif model === :darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0, 1e-13, DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = k[1],
        ε = 0.9,
        λ = λ[1](λ₀),
        κ = κ[1](κ₀),
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = k[2],
        ε = 0.95,
        λ = λ[2](3λ₀),
        κ = κ[2](10κ₀),
    )
    return _posed_charring((wood, char), transport)
end

function _posed_charring(solids, transport)
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    charring = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :wood,
        components = (solids..., gas, air),
        reactions = (charring,),
        gas_transport = transport,
    )
end

_posed_axes(a, b, c) = v -> PerAxis(a * v, b * v, c * v)

# The conductivities of the two solids along the material's axes.
const _posed_oriented_k = (PerAxis((0.20, 2.5e-4), 0.15, 0.12), PerAxis(0.12, 0.08, 0.07))

# The wood under Darcy flow whose permeability and transfer coefficient are `ρ` times as
# large along the grain as across it, on both solids, so that every mixture of the two has
# that one ratio; its conductivity per axis (`:per_axis`) or one law (`:one_law`).
function _posed_grained_wood(ρ; conduction = :per_axis)
    along = _posed_axes(ρ, 1.0, 1.0)
    k = conduction === :per_axis ? _posed_oriented_k : ((0.10, 1e-4), 0.08)
    return _posed_wood(:darcy; k, λ = (along, along), κ = (along, along))
end

# The wood under Darcy flow whose coefficients differ between all three axes, the two
# solids' ratios differing.
_posed_many_ratios() = _posed_wood(
    :darcy;
    k = _posed_oriented_k,
    λ = (_posed_axes(100.0, 1.0, 2.0), _posed_axes(20.0, 1.0, 1.5)),
    κ = (_posed_axes(1e3, 1.0, 3.0), _posed_axes(30.0, 1.0, 2.0)),
)

_posed_side() = ConvectiveBC(h = 10.0, T_inf = 300.0)
_posed_heated() = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0) + _posed_side()
_posed_air() = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))
_posed_film() = AmbientGasBC(_posed_air())

const _posed_x = collect(range(0.0, 0.04; length = 7))
const _posed_z = collect(range(0.0, 0.01; length = 5))

# `material` hot enough to react on `mesh`, its temperature and composition graded along
# the last coordinate, over 1 s.
_posed_problem(mesh, material, thermal, mass; orientation = nothing) = PyrolysisProblem(;
    mesh,
    material,
    bc_set = BoundaryConditionSet(; thermal, mass),
    T_initial = x -> 600.0 + 2e4 * x[end],
    ξ_initial = [
        x -> 450.0 - 1e4 * x[end],
        x -> 15.0 + 1e3 * x[end],
        x -> 0.5 + 20 * x[end],
        x -> 0.4,
    ],
    tspan = (0.0, 1.0),
    orientation,
)

# A slab of 4 cm × 1 cm on 6 × 4 cells whose columns stand on the bottom, its top heated
# and its sides convective. Gas leaves through the top, a film to air, the left side, a
# hydraulic resistance to air (a film where the material has an orientation), and the
# right side, in direct contact with gas and air; `sealed`, through none.
function _posed_slab(material; sealed = false, orientation = nothing)
    closed = ImpermeableBC()
    mass = if sealed
        (top = closed, bottom = closed, left = closed, right = closed)
    else
        resistance = ConvectivePressureBC(_posed_air(); resistance = 5e7, flow = :mass)
        reservoir =
            GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7))
        (
            top = _posed_film(),
            bottom = closed,
            left = orientation === nothing ? resistance : _posed_film(),
            right = AmbientGasBC(reservoir; film = nothing),
        )
    end
    thermal = (
        top = _posed_heated(),
        bottom = AdiabaticBC(),
        left = _posed_side(),
        right = _posed_side(),
    )
    return _posed_problem(
        box_mesh(_posed_x, _posed_z),
        material,
        thermal,
        mass;
        orientation,
    )
end

# The slab of the wood of one ratio, its grain along the rows (`grain = 1`) or along the
# columns (`grain = 2`).
_posed_grained_slab(ρ; conduction = :per_axis, grain = 1) = _posed_slab(
    _posed_grained_wood(ρ; conduction);
    orientation = grain_along(grain; radial = 3 - grain),
)

# A prepared problem's type is large and differs between decks, so the helpers taking one
# do not specialize on it.

# In silence: the solids fill less of the start's cells than the whole, which a moving
# mesh's setup warns of.
_posed_prepared(problem, energy; options...) =
    with_logger(() -> setup(problem; energy_state = energy, options...), NullLogger())
_posed_gas(@nospecialize(cp)) = find_kernel(GasTransportKernel, cp.def.kernels)
_posed_conduction_frames(@nospecialize(cp)) =
    find_kernel(ConductionKernel, cp.def.kernels).frames
_posed_exchanging(@nospecialize(cp)) = exchanging_faces(
    find_kernel(ThermalBoundaryKernel, cp.def.kernels),
    cp.def.setup.topology,
)
_posed_derived(@nospecialize(cp), u) =
    derive!(cp.ws.derived, u, cp.def.layout, cp.def.setup)

# The start with every node raised along its column by `rise(x, z)`.
function _posed_raised(rise, @nospecialize(cp))
    L, u = cp.def.layout, copy(cp.u0)
    for nd = 1:n_nodes(L)
        x, z = (cp.u0[position_index(L, nd, k)] for k = 1:2)
        u[position_index(L, nd, 2)] = z + rise(x, z)
    end
    return u
end

# The start with its rows tilted by `θ` degrees; `graded`, by an angle that grows from
# none at the bottom to `θ` at the top.
_posed_tilted(@nospecialize(cp), θ; graded = false) =
    _posed_raised((x, z) -> x * tand(graded ? θ * z / _posed_z[end] : θ), cp)

# The start with every other line of nodes lowered so that the top row's faces rise and
# fall in turn by the slope `t`.
function _posed_zigzag(@nospecialize(cp), t)
    Δ, H = _posed_x[2], _posed_z[end]
    return _posed_raised((x, z) -> isodd(round(Int, x / Δ)) ? -t * Δ * z / H : 0.0, cp)
end

# ============================================================================
# The share the two-point flux leaves out, against its closed forms
# ============================================================================

# The kernel `k` with every interior face but `f` sealed.
function _posed_open_at(
    k::GasTransportKernel{M,NC,NG,I,L,S,C,O,A},
    f,
) where {M,NC,NG,I,L,S,C,O,A}
    sealed = [e != f for e in eachindex(k.d_floor)]
    return GasTransportKernel{M,NC,NG,I,L,S,C,Vector{Bool},A}(
        k.model,
        k.gas,
        k.indices,
        k.d_floor,
        k.laws,
        k.masses,
        k.contact,
        sealed,
        k.frames,
    )
end

# The tangent of the angle between the normal of face `f` and the line its two-point flux
# is taken along, from its cell's centre to its neighbour's or, on the boundary, to its
# own.
function _posed_slope(g, topo, f)
    o, nb = topo.faces[f].cells
    n = g.face_normal[f]
    d = (nb == 0 ? g.face_center[f] : g.cell_center[nb]) - g.cell_center[o]
    return abs(n[1] * d[2] - n[2] * d[1]) / abs(dot(n, d))
end

# At the state `u`: the dropped conductance of the mesh, and of each face that carries
# gas, read with the others closed, beside the tangent `slope` of its angle.
function _posed_shares(@nospecialize(cp), u)
    ds, topo = _posed_derived(cp, u), cp.def.setup.topology
    kernel, exchanging = _posed_gas(cp), _posed_exchanging(cp)
    whole = dropped_conductance(kernel, ds, topo; exchanging)
    carrying = filter(f -> topo.faces[f].cells[2] != 0 || exchanging[f], 1:n_faces(topo))
    faces = map(carrying) do f
        only_f = [e == f && exchanging[f] for e in eachindex(exchanging)]
        r = dropped_conductance(_posed_open_at(kernel, f), ds, topo; exchanging = only_f)
        @test r.faces == 1
        (; r.largest, r.tilt, slope = _posed_slope(ds.geometry, topo, f))
    end
    return whole, faces
end

const _posed_flow_models = (:darcy, :dusty)

# Rows tilted by `θ` leave every face's line `θ` off its normal, on the faces of the rows
# and on those of the columns alike, and a conductance alike in every direction then has
# the part `tan θ` of itself across that line. The faces that carry gas are the 38 between
# two cells, the 6 of the top and the 4 of each side.
function _posed_alike(model, energy)
    cp = _posed_prepared(_posed_slab(_posed_wood(model)), energy; _moving...)
    @testset "rows tilted by $(θ)°" for θ in (5.0, 17.0, 30.0)
        whole, faces = _posed_shares(cp, _posed_tilted(cp, θ))
        @test whole.faces == length(faces) == 52
        @test abs(whole.largest - tand(θ)) <= 1e-12
        @test abs(whole.tilt - deg2rad(θ)) <= 1e-12
        @test all(r -> abs(r.largest - tand(θ)) <= 1e-12, faces)
        @test all(r -> abs(r.tilt - deg2rad(θ)) <= 1e-12, faces)
        @test all(r -> abs(r.slope - tand(θ)) <= 1e-12, faces)
    end
    return nothing
end

@testset "the dropped conductance of rows tilted by θ in a material that conducts alike in every direction is tan θ: $model, $energy form" for model in
                                                                                                                                               _posed_flow_models,
    energy in _forms

    _posed_alike(model, energy)
end

# A grain convected with the mesh keeps to the rows, or to the columns, so one of a face's
# normal and its line lies along the grain or across it: the part of the conductance across
# that line is the one across the grain times the tangent of the face's angle, and over the
# conductance along the grain it is that tangent over the ratio `ρ` of the two. On the
# faces whose edge lies along the grain at the start, the frame's first axis is the face's
# edge; and the gas transport and the conduction, where it has frames, read one frame.
function _posed_grained(ρ, conduction, grain, tilts, energy)
    problem = _posed_grained_slab(ρ; conduction, grain)
    cp = _posed_prepared(problem, energy; _moving...)
    topo, at_rest = cp.def.setup.topology, problem.mesh.positions
    gas, heat = _posed_gas(cp).frames, _posed_conduction_frames(cp)
    along = filter(1:n_faces(topo)) do f
        a, b = topo.faces[f].nodes
        at_rest[a][3-grain] == at_rest[b][3-grain]
    end
    @test length(along) == (grain == 1 ? 6 * 5 : 4 * 7)
    @testset "rows tilted by $(θ)°$(graded ? " at the top, by none at the bottom" : "")" for (
            θ,
            graded,
        ) in tilts

        whole, faces = _posed_shares(cp, _posed_tilted(cp, θ; graded))
        @test whole.faces == length(faces) == 52
        @test abs(whole.largest - tan(whole.tilt) / ρ) <= 1e-12
        @test abs(whole.largest - maximum(r -> r.slope, faces) / ρ) <= 1e-12
        @test all(r -> abs(r.largest - r.slope / ρ) <= 1e-12, faces)
        graded || @test abs(whole.largest - tand(θ) / ρ) <= 1e-12
        ds = cp.ws.derived
        off_the_edge = maximum(along) do f
            a, b = topo.faces[f].nodes
            t = normalize(ds.geometry.node_position[b] - ds.geometry.node_position[a])
            P = _frame(gas, ds, f)
            abs(P[1, 1] * t[2] - P[2, 1] * t[1])
        end
        @test off_the_edge <= 1e-14
        conduction === :per_axis &&
            @test all(f -> _frame(gas, ds, f) == _frame(heat, ds, f), 1:n_faces(topo))
    end
    return nothing
end

const _posed_along_grain = ("along the rows", "along the columns")
const _posed_ratios = ((1e2, 1), (1e3, 1), (1e2, 2))
const _posed_steep_tilts = ((5.0, false), (5.0, true), (17.0, false), (17.0, true))

@testset "the dropped conductance of a grain convected along rows tilted by θ is tan θ over the ratio: conduction $conduction, grain $(_posed_along_grain[grain]), ratio $ρ, $energy form" for (
        ρ,
        grain,
    ) in _posed_ratios,
    conduction in (:per_axis, :one_law),
    energy in _forms

    _posed_grained(ρ, conduction, grain, _posed_steep_tilts, energy)
end

# A material ten times as permeable across its grain as along it: the share is ten times
# the tangent of the tilt, 0.2968 on rows tilted by 1.7°, where a share of the largest
# conductance would read 0.0297.
@testset "the dropped conductance of a grain less permeable than the directions across it is tan θ over the ratio: conduction $conduction, grain $(_posed_along_grain[grain]), $energy form" for grain =
        1:2,
    conduction in (:per_axis, :one_law),
    energy in _forms

    _posed_grained(0.1, conduction, grain, ((1.7, false), (5.0, false)), energy)
end

# ============================================================================
# The stop of a solve on that share
# ============================================================================

# The stop a solve of `cp` is given, with the outcome it writes.
function _posed_stop(@nospecialize(cp))
    outcome = Ref(:none)
    return Integration._misalignment_end(DomainCheck(cp), outcome), outcome
end

# The stop as a solve builds it, at rows tilted by `below` and then by `above` degrees,
# on either side of its limit: it passes the first in silence and ends the solve at the
# second, with `warning`.
function _posed_ends_between(@nospecialize(cp), below, above, warning)
    stop, outcome = _posed_stop(cp)
    under, over = _posed_tilted(cp, below), _posed_tilted(cp, above)
    ended = @test_logs min_level = Logging.Warn stop.condition(under, 0.25, nothing)
    @test ended === false
    @test outcome[] === :none
    ended = @test_logs (:warn, warning) min_level = Logging.Warn stop.condition(
        over,
        0.5,
        nothing,
    )
    @test ended === true
    @test outcome[] === :misaligned
    return nothing
end

# At 16.5° the share is 0.2962 and at 16.9° it is 0.3038, where the angle itself, 0.2950
# rad, is still below the limit.
function _posed_ends_alike(energy)
    slab = _posed_slab(_posed_wood(:darcy); sealed = true)
    cp = _posed_prepared(slab, energy; _moving...)
    _posed_ends_between(
        cp,
        16.5,
        16.9,
        r"the solve ends at t = .*, where the two-point flux leaves out 0\.30\d+ of the gas conductance along the grain at the face \d+ \(its row tilted by 16\.9\d*°\): :misaligned",
    )
    return nothing
end

@testset "the solve ends at :misaligned where the dropped conductance passes its limit, $energy form" for energy in
                                                                                                          _forms

    _posed_ends_alike(energy)
end

# Ten times as permeable across the grain as along it, the rows need a tenth of the slope:
# the share is 0.2968 at 1.7° and 0.3055 at 1.75°.
function _posed_ends_grained(energy)
    cp = _posed_prepared(_posed_grained_slab(0.1), energy; _moving...)
    _posed_ends_between(
        cp,
        1.7,
        1.75,
        r"the solve ends at t = .*, where the two-point flux leaves out 0\.30\d+ of the gas conductance along the grain at the face \d+ \(its row tilted by 1\.75\d*°\): :misaligned",
    )
    return nothing
end

@testset "the solve ends at :misaligned on rows a tenth as steep where the grain is ten times less permeable than the directions across it, $energy form" for energy in
                                                                                                                                                              _forms

    _posed_ends_grained(energy)
end

# The wood on a line of the slab's height, its top open to air through the film.
_posed_line() = _posed_problem(
    line_mesh(_posed_z),
    _posed_wood(:darcy),
    (top = _posed_heated(), bottom = AdiabaticBC()),
    (top = _posed_film(), bottom = ImpermeableBC()),
)

# The slab of a wood that moves no gas through its pores, every side closed to gas.
function _posed_still_slab()
    solid(name; options...) = SolidComponent(name; λ = 0.0, κ = 0.0, options...)
    wood =
        solid(:wood; ρ_intrinsic = 1500.0, ρ = 500.0, c = 1500.0, k = (0.10, 1e-4), ε = 0.9)
    char = solid(:char; ρ_intrinsic = 1800.0, ρ = 150.0, c = 1100.0, k = 0.08, ε = 0.95)
    return _posed_slab(_posed_charring((wood, char), LumpedTransfer()); sealed = true)
end

_posed_condition_type(@nospecialize(cp)) = typeof(first(_posed_stop(cp)).condition)

# Whether a solve of `cp` watches the tilt of its rows.
_posed_watches(@nospecialize(cp)) =
    Integration._watches_tilt(_posed_gas(cp), cp.def.layout, cp.def.setup.topology)

# The stop of a fixed mesh and of a line is the one that reads the angle of the flux's
# direction, whose condition is a function of its own: the slab at rest and the line have
# the same one, the moving slabs another.
function _posed_watched(energy)
    slab = _posed_slab(_posed_wood(:darcy))
    alike = _posed_prepared(slab, energy; _moving...)
    grained = _posed_prepared(_posed_grained_slab(1e2), energy; _moving...)
    fixed = _posed_prepared(slab, energy; use_ale = false)
    line = _posed_prepared(_posed_line(), energy; use_ale = true)
    still = _posed_prepared(_posed_still_slab(), energy; _moving...)
    @test _posed_watches(alike) === true
    @test _posed_watches(grained) === true
    @test _posed_watches(line) === false
    @test _posed_watches(fixed) === false
    @test _posed_gas(line) !== nothing
    @test _posed_gas(fixed) !== nothing
    @test _posed_gas(still) === nothing
    @test _posed_watches(still) === false
    @test _posed_condition_type(fixed) === _posed_condition_type(line)
    @test _posed_condition_type(fixed) === _posed_condition_type(still)
    @test _posed_condition_type(alike) === _posed_condition_type(grained)
    @test _posed_condition_type(alike) !== _posed_condition_type(fixed)
    stop, outcome = _posed_stop(fixed)
    @test stop.condition(copy(fixed.u0), 0.0, nothing) === false
    @test outcome[] === :none
    return nothing
end

@testset "the tilt is watched on a moving mesh with gas transport, and nowhere else, $energy form" for energy in
                                                                                                       _forms

    _posed_watched(energy)
end

# ============================================================================
# What the gas transport holds on a moving mesh
# ============================================================================

# The cells of a mesh a closure moves are the solid's, so nothing crosses a face by the
# mesh's own motion; the nodes of a line under a correction move against the solid, and
# its kernels carry that flux.
_posed_relative_flux(@nospecialize(cp)) = find_kernel(RelativeFluxKernel, cp.def.kernels)
function _posed_carries_no_relative_flux(energy)
    relative(problem; options...) =
        _posed_relative_flux(_posed_prepared(problem, energy; options...))
    @testset "$model" for model in (:lumped, :darcy, :dusty)
        @test relative(_posed_slab(_posed_wood(model)); _moving...) === nothing
    end
    @testset "per axis" begin
        @test relative(_posed_grained_slab(1e2); _moving...) === nothing
    end
    @testset "a line under a correction" begin
        correction = EquidistributionCorrection()
        @test relative(_posed_line(); use_ale = true, correction) isa RelativeFluxKernel
    end
    return nothing
end

@testset "a moving mesh under a closure carries no relative flux, $energy form" for energy in
                                                                                    _forms

    _posed_carries_no_relative_flux(energy)
end

# The gas transport of a wood with a grain holds the frames convected with the mesh, and
# the setup of the state holds them for the residual to form at each state, whether the
# conduction has a table of its own or none: on tilted rows the frames of a slab whose gas
# transport alone holds them are, in every bit, those of the slab whose conduction does too,
# and at every face other than those of the mesh at rest.
function _posed_frames_turn(energy)
    both, alone = map((:per_axis, :one_law)) do conduction
        slab = _posed_grained_slab(1e2; conduction)
        _posed_prepared(slab, energy; _moving...)
    end
    @test _posed_convected(_posed_conduction_frames(both))
    @test _posed_conduction_frames(alone) === nothing
    @test _posed_same(both.def.setup.frames, _posed_conduction_frames(both))
    @test _posed_same(alone.def.setup.frames, _posed_gas(alone).frames)
    turned, turned_alone = _posed_turned_frames(both), _posed_turned_frames(alone)
    @test turned == turned_alone
    @test turned == _posed_face_frames(_posed_conduction_frames(both), both.ws.derived)
    at_rest = [Q[SOneTo(2), :] for Q in _posed_gas(both).frames.reference]
    @test all(turned .!= at_rest)
    return nothing
end

# Frames hold the materials along the axes: these say what they are without printing them.
_posed_convected(@nospecialize(frames)) = frames isa ConvectedFrames
_posed_same(@nospecialize(a), @nospecialize(b)) = a === b

_posed_face_frames(@nospecialize(frames), ds) =
    [_frame(frames, ds, f) for f in axes(ds.frame, 2)]

# The frames the gas transport of `cp` reads on rows tilted by 17°, at every face.
function _posed_turned_frames(@nospecialize(cp))
    gas = _posed_gas(cp).frames
    @test _posed_convected(gas)
    @test gas.reference === cp.def.setup.frames.reference
    @test gas.inverse === cp.def.setup.frames.inverse
    ds = _posed_derived(cp, _posed_tilted(cp, 17.0))
    @test size(ds.frame) == (6, n_faces(cp.def.setup.topology))
    return _posed_face_frames(gas, ds)
end

@testset "the gas transport's frames turn with a moving mesh, with or without frames of the conduction, $energy form" for energy in
                                                                                                                          _forms

    _posed_frames_turn(energy)
end

# ============================================================================
# The allocations of what a solve reads at every accepted step
# ============================================================================

# The bytes each reading allocates, made once before it is measured and in the same
# function: the stop's condition is called through a wrapper of a fixed signature, and the
# first call through such a wrapper after any method has been defined allocates.
function _posed_dropped_bytes(kernel, ds, topo, exchanging)
    dropped_conductance(kernel, ds, topo; exchanging)
    return @allocated dropped_conductance(kernel, ds, topo; exchanging)
end
function _posed_alternation_bytes(rows, face_normal)
    row_alternation(rows, face_normal)
    return @allocated row_alternation(rows, face_normal)
end
function _posed_condition_bytes(stop, u)
    stop.condition(u, 0.0, nothing)
    return @allocated stop.condition(u, 0.0, nothing)
end

# At the states `states` of `cp`, which the stop passes, so that it reads both the share
# and the rows' alternation: the share, the alternation and the stop's condition, which
# derives the state first.
function _posed_no_allocations(@nospecialize(cp), states)
    topo, kernel, exchanging = cp.def.setup.topology, _posed_gas(cp), _posed_exchanging(cp)
    at_rest = _posed_derived(cp, cp.u0).geometry
    rows = row_faces(topo, at_rest.node_position, at_rest.face_normal)
    stop, _ = _posed_stop(cp)
    @testset "$name" for (name, u) in states
        ds = _posed_derived(cp, u)
        @test _posed_dropped_bytes(kernel, ds, topo, exchanging) == 0
        @test _posed_alternation_bytes(rows, ds.geometry.face_normal) == 0
        @test stop.condition(u, 0.0, nothing) === false
        @test _posed_condition_bytes(stop, u) == 0
    end
    return nothing
end

_posed_per_axis_slab() =
    _posed_slab(_posed_many_ratios(); orientation = grain_along(1; radial = 2))

function _posed_no_allocations_posed(energy)
    @testset "the gas slab" begin
        cp = _posed_prepared(_posed_slab(_posed_wood(:darcy)), energy; _moving...)
        _posed_no_allocations(
            cp,
            ("the start" => copy(cp.u0), "a zigzag" => _posed_zigzag(cp, 0.05)),
        )
        # Rows tilted by 17° end the solve on the slab that conducts alike in every
        # direction: the share is read there apart from the stop.
        ds = _posed_derived(cp, _posed_tilted(cp, 17.0))
        @test _posed_dropped_bytes(
            _posed_gas(cp),
            ds,
            cp.def.setup.topology,
            _posed_exchanging(cp),
        ) == 0
    end
    @testset "the gas slab with a grain" begin
        cp = _posed_prepared(_posed_per_axis_slab(), energy; _moving...)
        _posed_no_allocations(
            cp,
            (
                "the start" => copy(cp.u0),
                "a zigzag" => _posed_zigzag(cp, 0.05),
                "rows tilted by 17°" => _posed_tilted(cp, 17.0),
            ),
        )
    end
    return nothing
end

@testset "the dropped conductance and the stop's test allocate nothing, $energy form" for energy in
                                                                                          _forms

    _posed_no_allocations_posed(energy)
end

if !_fast()
    # At the state a solve of the slab with a grain ends in after 1 s.
    function _posed_no_allocations_solved(energy)
        problem = _posed_per_axis_slab()
        sol = with_logger(
            () -> solve(problem; energy_state = energy, _moving...),
            NullLogger(),
        )
        @test sol.retcode === :Success
        @test sol.t[end] == 1.0
        cp = _posed_prepared(problem, energy; _moving...)
        _posed_no_allocations(
            cp,
            ("the solve's end" => Vector{Float64}(sol.raw_solution.u[end]),),
        )
        return nothing
    end

    @testset "at the end of a solve the dropped conductance and the stop's test allocate nothing, $energy form" for energy in
                                                                                                                    _forms

        _posed_no_allocations_solved(energy)
    end
end

# Gas transport on a section that the column closure moves: how far the mesh's rows
# alternate from one column to the next, the end of a solve where they alternate too far
# or where the two-point flux leaves out too much of a face's conductance, the sealed slab
# solved under the three transport models, and the left-out share at every output time.

# The forms in which the slab open to its gas is solved: a form's first solve of it compiles
# for minutes, so the fast tier takes one.
const _stops_open_forms = _fast() ? (:temperature,) : _forms

# ============================================================================
# Rows of given slopes
# ============================================================================

const _stops_length, _stops_height = 0.04, 0.01

# A box of `nx × nz` equal cells, 4 cm × 1 cm, its columns along the height.
_stops_box(nx, nz) = box_mesh(
    collect(range(0.0, _stops_length; length = nx + 1)),
    collect(range(0.0, _stops_height; length = nz + 1)),
)

# The nodes of a box at the reference `positions`, each line of nodes stretched along
# itself from its foot so that the top row has the slope `slopes[k]` over column `k`.
function _stops_sloped(positions, slopes)
    width = _stops_length / length(slopes)
    tops = _stops_height .+ width .* [0.0; cumsum(slopes)]
    return map(positions) do p
        SVector(p[1], p[2] / _stops_height * tops[round(Int, p[1]/width)+1])
    end
end

# Slopes `±t` from one column to the next: every other line of nodes lowered.
_stops_zigzag(t, nx) = [isodd(k) ? -t : t for k = 1:nx]

function _stops_normals(topo, positions)
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reinterpret(Float64, positions), topo.cross_section, topo)
    return g.face_normal
end
_stops_rows(topo, positions) = row_faces(topo, positions, _stops_normals(topo, positions))

# ============================================================================
# How far rows alternate
# ============================================================================

# The top row's slopes over 20 columns, and the alternation they have by its definition:
# half the smaller of the two changes of slope at a face whose slope lies beyond those of
# both faces beside it, zero elsewhere. The hump lowers the lines of nodes by a half sine
# whose steepest face is tilted by 23.7°. In the bend beside a small zigzag the third and
# the fourth face alternate, by the change of 0.052 between them, which is smaller than
# the changes beside it. Rows that rise over two columns and fall over the next two hold
# no face that lies beyond both beside it: the measure reads zero there whatever their
# slope, and does not see them.
_stops_hump(k) = sinpi((k - 1) / 20) - sinpi(k / 20)
const _stops_profiles = (
    ("a zigzag of slope 0.05", _stops_zigzag(0.05, 20), 0.05),
    ("a zigzag of slope 0.2", _stops_zigzag(0.2, 20), 0.2),
    ("a zigzag of slope 0.3", _stops_zigzag(0.3, 20), 0.3),
    ("the reference", zeros(20), 0.0),
    ("a hump", [tand(23.7) * _stops_hump(k) / _stops_hump(20) for k = 1:20], 0.0),
    ("a single bend", [k > 10 ? 0.3 : 0.0 for k = 1:20], 0.0),
    (
        "a bend beside a small zigzag",
        [-0.604; -0.164; -0.036; -0.088; -0.029; zeros(15)],
        min(0.128, 0.052) / 2,
    ),
    (
        "rows that rise over two columns and fall over the next two, which it does not see",
        repeat([0.3, 0.3, -0.3, -0.3], 5),
        0.0,
    ),
)

@testset "the alternation of rows that zigzag by a slope is that slope, and of a hump, a bend or rows that rise over two columns and fall over two zero" begin
    mesh = _stops_box(20, 4)
    topo = mesh.topology
    rows = _stops_rows(topo, mesh.positions)
    @testset "$name" for (name, slopes, alternation) in _stops_profiles
        posed = _stops_sloped(mesh.positions, slopes)
        found = row_alternation(rows, _stops_normals(topo, posed))
        @test abs(found.largest - alternation) <= 1e-12
        alternation > 0 && @test found.face in boundary_faces(topo, :top)
    end
    @testset "a mesh that declares no columns has no rows" begin
        ring = annulus_mesh([0.01, 0.015, 0.02], 8)
        @test_throws ArgumentError("the mesh declares no columns") _stops_rows(
            ring.topology,
            ring.positions,
        )
    end
end

# ============================================================================
# The gas slabs
# ============================================================================

# A wood that chars and makes a pyrolysis gas, with air in its pores, under one of the
# three transport models: the lumped law with the gas transfer coefficient alone, the
# lumped law with Darcy flow, the dusty-gas law. `oriented` gives the conductivity, the
# gas transfer coefficient and the permeability per material axis, the first the grain.
_stops_axes(v, r) = PerAxis(r[1] * v, r[2] * v, r[3] * v)
function _stops_wood(model; oriented = false)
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
            _stops_axes(λ, (100.0, 1.0, 2.0)),
            _stops_axes(κ, (1e3, 1.0, 3.0)),
            _stops_axes(3λ, (20.0, 1.0, 1.5)),
            _stops_axes(10κ, (30.0, 1.0, 2.0)),
        ) : ((0.10, 1e-4), 0.08, λ, κ, 3λ, 10κ)
    return Material(
        name = :wood,
        components = (
            SolidComponent(
                :wood;
                ρ_intrinsic = 1500.0,
                ρ = 500.0,
                c = 1500.0,
                k = kw,
                ε = 0.9,
                λ = λw,
                κ = κw,
            ),
            SolidComponent(
                :char;
                ρ_intrinsic = 1800.0,
                ρ = 150.0,
                c = 1100.0,
                k = kc,
                ε = 0.95,
                λ = λc,
                κ = κc,
            ),
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
            GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026),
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
        gas_transport = transport,
    )
end

# The slab of `nx × nz` cells, its start graded through the height, its top heated, its
# sides losing heat by convection and its bottom adiabatic, with the conditions `mass` on
# its gas.
function _stops_slab(material, nx, nz, mass; t_end = 1.0, options...)
    side = ConvectiveBC(h = 10.0, T_inf = 300.0)
    heated =
        RadiativeFluxBC(5e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)
    return PyrolysisProblem(;
        mesh = _stops_box(nx, nz),
        material,
        bc_set = BoundaryConditionSet(;
            thermal = (top = heated, bottom = AdiabaticBC(), left = side, right = side),
            mass,
        ),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = [
            x -> 450.0 - 1e4 * x[2],
            x -> 15.0 + 1e3 * x[2],
            x -> 0.5 + 20 * x[2],
            x -> 0.4,
        ],
        tspan = (0.0, t_end),
        options...,
    )
end

# The slab closed to its gas on every side.
function _stops_sealed_slab(model, nx, nz)
    closed = ImpermeableBC()
    mass = (top = closed, bottom = closed, left = closed, right = closed)
    return _stops_slab(_stops_wood(model), nx, nz, mass)
end

# The slab of 6 × 4 cells whose grain lies along its rows, under Darcy flow, the wood's
# gas transfer coefficient 100 times and its permeability 1000 times larger along the
# grain than along the columns: open to air through a film on its top and its left side,
# in direct contact with a reservoir on its right side.
function _stops_grained_slab(; options...)
    film =
        AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,)))
    contact = AmbientGasBC(
        GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7));
        film = nothing,
    )
    return _stops_slab(
        _stops_wood(:darcy; oriented = true),
        6,
        4,
        (top = film, bottom = ImpermeableBC(), left = film, right = contact);
        orientation = grain_along(1; radial = 2),
        options...,
    )
end

# A prepared problem's gas transport, its thermal boundary, and the faces its gas crosses.
function _stops_transport(cp)
    kernel = find_kernel(GasTransportKernel, cp.def.kernels)
    boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    return kernel, boundary, exchanging_faces(boundary, cp.def.setup.topology)
end

# ============================================================================
# The end of a solve at the limits as they stand
# ============================================================================

# The state of `cp` at its start with every other line of nodes lowered, so that its rows
# zigzag by the slope `t`.
function _stops_zigzag_state(cp, t)
    L = cp.def.layout
    u = copy(cp.u0)
    reference = cp.problem.mesh.positions
    for (nd, x) in enumerate(_stops_sloped(reference, _stops_zigzag(t, 6))), k = 1:2
        u[position_index(L, nd, k)] = x[k]
    end
    return u
end

# Rows that zigzag by a slope of 0.19 pass and rows that zigzag by 0.21 end the solve,
# while the flux leaves out less than 0.003 of the conductance along the grain at both.
# The states are placed by hand: a mesh built with such rows is its own reference, against
# which it does not alternate.
function _stops_ends_on_a_zigzag(energy)
    cp = setup(_stops_grained_slab(); energy_state = energy, _moving...)
    def, topo = cp.def, cp.def.setup.topology
    kernel, _, exchanging = _stops_transport(cp)
    rows = _stops_rows(topo, cp.problem.mesh.positions)
    outcome = Ref(:none)
    stop = _misalignment_end(DomainCheck(cp), outcome)
    readings(u) = begin
        ds = derive!(cp.ws.derived, u, def.layout, def.setup)
        dropped = dropped_conductance(kernel, ds, topo; exchanging)
        dropped, row_alternation(rows, ds.geometry.face_normal)
    end

    below = _stops_zigzag_state(cp, 0.19)
    dropped, alternation = readings(below)
    @test abs(alternation.largest - 0.19) <= 1e-12
    @test dropped.largest < 0.003
    ends = @test_logs min_level = Logging.Warn stop.condition(below, 0.25, nothing)
    @test !ends
    @test outcome[] === :none

    above = _stops_zigzag_state(cp, 0.21)
    dropped, alternation = readings(above)
    @test abs(alternation.largest - 0.21) <= 1e-12
    @test dropped.largest < 0.003
    warning = Regex(
        "^solve\\(\\): the solve ends at t = 0\\.5, where the mesh's rows alternate from " *
        "one column to the next by a slope of 0\\.21\\d* at the face $(alternation.face) " *
        "\\(at most 0\\.2 is accepted\\): :misaligned\$",
    )
    ends = @test_logs (:warn, warning) min_level = Logging.Warn stop.condition(
        above,
        0.5,
        nothing,
    )
    @test ends
    @test outcome[] === :misaligned
    return nothing
end

@testset "the solve ends at :misaligned where the rows alternate past their limit, the dropped conductance below its own: $energy form" for energy in
                                                                                                                                            _forms

    _stops_ends_on_a_zigzag(energy)
end

# ============================================================================
# The first accepted state past a limit
# ============================================================================

# A callback that reads the dropped conductance and the rows' alternation at every state a
# solve of `cp`'s problem accepts, and the vector it writes them to.
function _stops_recorder(cp)
    def, topo = cp.def, cp.def.setup.topology
    kernel, _, exchanging = _stops_transport(cp)
    rows = _stops_rows(topo, cp.problem.mesh.positions)
    readings(u, t) = begin
        ds = derive!(cp.ws.derived, u, def.layout, def.setup)
        dropped = dropped_conductance(kernel, ds, topo; exchanging)
        (; t, dropped, alternation = row_alternation(rows, ds.geometry.face_normal))
    end
    states = [readings(cp.u0, 0.0)]
    record = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> push!(states, readings(integrator.u, integrator.t));
        save_positions = (false, false),
    )
    return record, states
end

# The solve of `problem` beside a second end of the solve's own kind, built on a set-up of
# its own, which holds the limits `limits` names and the solve's elsewhere: the solution,
# the accepted states as `_stops_recorder` reads them, the second end's outcome, and what the
# solve warned of.
function _stops_recorded(problem, energy; limits...)
    cp = setup(problem; energy_state = energy, _moving...)
    kernel, boundary, _ = _stops_transport(cp)
    outcome = Ref(:none)
    record, states = _stops_recorder(cp)
    stop = _tilt_end(DomainCheck(cp), kernel, boundary, outcome; limits...)
    logger = Test.TestLogger(min_level = Logging.Warn)
    solution = with_logger(logger) do
        solve(problem; energy_state = energy, _moving..., callback = (record, stop))
    end
    warnings = filter(startswith("solve()"), [string(log.message) for log in logger.logs])
    return (; solution, states, outcome = outcome[], warnings)
end

# The solve ended at the first state it accepted whose reading passes `limit`, with `text`
# as its one warning. The end that holds the lowered limit ended it: the solve's own names
# no outcome.
function _stops_ended_at_the_first(run, reading, limit, text)
    @test run.solution.retcode === :Terminated
    @test run.outcome === :misaligned
    @test run.solution.outcome === :none
    @test length(run.states) == run.solution.statistics.accepted + 1
    @test run.solution.t[end] == run.states[end].t < 1.0
    @test reading(run.states[end]) > limit
    @test all(state -> reading(state) <= limit, run.states[1:(end-1)])
    @test run.warnings == [text]
    return nothing
end

# The sealed slab of 20 × 10 cells, under a limit of 0.02 on the dropped conductance.
function _stops_ends_on_the_dropped_conductance(energy)
    run = _stops_recorded(_stops_sealed_slab(:darcy, 20, 10), energy; dropped_limit = 0.02)
    (; t, dropped) = run.states[end]
    text =
        "solve(): the solve ends at t = $t, where the two-point flux leaves out " *
        "$(round(dropped.largest; sigdigits = 4)) of the gas conductance along the grain " *
        "at the face $(dropped.face) (its row tilted by " *
        "$(round(rad2deg(dropped.tilt); sigdigits = 4))°): :misaligned"
    _stops_ended_at_the_first(run, state -> state.dropped.largest, 0.02, text)
    return nothing
end

@testset "the solve ends at the first accepted state whose dropped conductance passes the limit: $energy form" for energy in
                                                                                                                   _forms

    _stops_ends_on_the_dropped_conductance(energy)
end

# The slab whose grain lies along its rows, under a limit of 0.012 on their alternation.
function _stops_ends_on_the_alternation(energy)
    run = _stops_recorded(_stops_grained_slab(), energy; alternation_limit = 0.012)
    (; t, alternation) = run.states[end]
    text =
        "solve(): the solve ends at t = $t, where the mesh's rows alternate from one " *
        "column to the next by a slope of " *
        "$(round(alternation.largest; sigdigits = 4)) at the face $(alternation.face) " *
        "(at most 0.012 is accepted): :misaligned"
    _stops_ended_at_the_first(run, state -> state.alternation.largest, 0.012, text)
    return nothing
end

@testset "the solve ends at the first accepted state whose rows alternate past the limit: $energy form" for energy in
                                                                                                            _stops_open_forms

    _stops_ends_on_the_alternation(energy)
end

# The same slab reaches its end time under the solve's own limits, its rows alternating by
# more than 0.012 on the way.
function _stops_reaches_its_end(energy)
    run = _stops_recorded(_stops_grained_slab(), energy)
    @test run.solution.retcode === :Success
    @test run.solution.outcome === run.outcome === :none
    @test run.solution.t[end] == 1.0
    @test isempty(run.warnings)
    largest = maximum(state -> state.alternation.largest, run.states)
    @test 0.012 < largest < ROW_ALTERNATION_LIMIT
    return nothing
end

@testset "the slab whose rows alternate past a lowered limit reaches its end under the solve's own: $energy form" for energy in
                                                                                                                      _stops_open_forms

    _stops_reaches_its_end(energy)
end

# ============================================================================
# The sealed slab under the three transport models
# ============================================================================

# The share the flux leaves out stays below its limit at every output time and at every
# accepted state.
function _stops_sealed_slab_solves(model, nx, nz, energy)
    (; solution, states) = _stops_recorded(_stops_sealed_slab(model, nx, nz), energy)
    @test solution.retcode === :Success
    @test solution.outcome === :none
    series = solution.gas.dropped_conductance
    @test all(isfinite, series)
    @test 0 < maximum(series) < DROPPED_CONDUCTANCE_LIMIT
    @test all(state -> state.dropped.largest < DROPPED_CONDUCTANCE_LIMIT, states)
    return nothing
end

@testset "the sealed gas slab moving solves under every transport model: $model, $energy form" for model in
                                                                                                   (
        :lumped,
        :darcy,
        :dusty,
    ),
    energy in _forms

    _stops_sealed_slab_solves(model, 6, 4, energy)
end

if !_fast()
    @testset "the sealed gas slab moving at 20 × 10 cells solves under every transport model: $model, $energy form" for model in
                                                                                                                        (
            :lumped,
            :darcy,
            :dusty,
        ),
        energy in _forms

        _stops_sealed_slab_solves(model, 20, 10, energy)
    end
end

# ============================================================================
# The dropped conductance at the output times
# ============================================================================

# Every entry is the share the flux leaves out at the state saved at that time, derived as
# the solve's outputs derive theirs: in one workspace started at the start's temperatures
# and taken through the saved times in order.
function _stops_output_series(energy)
    problem = _stops_grained_slab(; t_end = 0.05, output_times = collect(0.0:0.0125:0.05))
    sol = _stops_recorded(problem, energy).solution
    @test sol.retcode === :Success
    cp = setup(problem; energy_state = energy, _moving...)
    def = cp.def
    kernel, _, exchanging = _stops_transport(cp)
    series = sol.gas.dropped_conductance
    @test length(series) == length(sol.t) == 5
    @test snapshot_times(sol) == sol.t
    ds, _ = buffers(ResidualWorkspace(def, cp.T0), def, Float64)
    @testset "output time $k" for k in eachindex(sol.t)
        derive!(ds, sol.snapshots.states[k], def.layout, def.setup)
        @test isfinite(series[k])
        @test series[k] ==
              dropped_conductance(kernel, ds, def.setup.topology; exchanging).largest
    end
    # The rows tilt as the solid shrinks.
    @test series[end] > series[1]
    return nothing
end

@testset "the dropped conductance at every output time of a moving mesh: $energy form" for energy in
                                                                                           _stops_open_forms

    _stops_output_series(energy)
end

# Whole solves of gas transport on a section that the column closure moves: a slab with
# three open boundaries under each transport model and a slab whose grain lies along its
# rows, each to its end, and the ledgers of a sealed slab.

const _whole_models = (:lumped, :darcy, :dusty)

# ============================================================================
# The slabs
# ============================================================================

# A wood that chars and makes a pyrolysis gas (wood, char, the gas, air in its pores)
# under one of the three transport models: the lumped law with the gas transfer
# coefficient alone, the lumped law with Darcy flow, the dusty-gas law. With a `ratio` the
# transfer coefficient and the permeability are that many times larger along the first
# material axis than across it, on both solids, and the conductivity differs by axis.
function _whole_wood(model; ratio = nothing)
    λ, κ, transport = if model === :lumped
        1e-5, 0.0, LumpedTransfer()
    elseif model === :darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0, 1e-13, DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end
    along(v) = ratio === nothing ? v : PerAxis(ratio * v, v, v)
    k_wood, k_char = if ratio === nothing
        (0.10, 1e-4), 0.08
    else
        PerAxis((0.20, 2.5e-4), 0.15, 0.12), PerAxis(0.12, 0.08, 0.07)
    end
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = k_wood,
        ε = 0.9,
        λ = along(λ),
        κ = along(κ),
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = k_char,
        ε = 0.95,
        λ = along(3λ),
        κ = along(10κ),
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    pyrolysis = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :wood,
        components = (wood, char, gas, air),
        reactions = (pyrolysis,),
        gas_transport = transport,
    )
end

# A slab of 4 cm × 1 cm in `nx` × `nz` cells, which declares its last axis as its columns.
_whole_mesh(nx, nz) =
    box_mesh(range(0.0, 0.04; length = nx + 1), range(0.0, 0.01; length = nz + 1))

_whole_air() = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))

# The slab of 20 × 10 cells to 1 s, its top heated and its start graded in depth. Open, its
# gas leaves through the top's film, through :left behind a hydraulic resistance and
# through :right in direct contact with a reservoir at a higher pressure, the bottom
# closed; sealed, no face lets any through.
function _whole_heated_slab(model; sealed)
    mixture = GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7))
    side = ConvectiveBC(h = 10.0, T_inf = 300.0)
    thermal = (
        top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0) + side,
        bottom = AdiabaticBC(),
        left = side,
        right = side,
    )
    closed = ImpermeableBC()
    mass = if sealed
        (top = closed, bottom = closed, left = closed, right = closed)
    else
        (
            top = AmbientGasBC(_whole_air()),
            bottom = closed,
            left = ConvectivePressureBC(_whole_air(); resistance = 5e7, flow = :mass),
            right = AmbientGasBC(mixture; film = nothing),
        )
    end
    return PyrolysisProblem(;
        mesh = _whole_mesh(20, 10),
        material = _whole_wood(model),
        bc_set = BoundaryConditionSet(; thermal, mass),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = [
            x -> 450.0 - 1e4 * x[2],
            x -> 15.0 + 1e3 * x[2],
            x -> 0.5 + 20 * x[2],
            x -> 0.4,
        ],
        tspan = (0.0, 1.0),
        output_times = [0.0, 1.0],
    )
end

# The heated slab set up on the mesh its column closure moves. Its condensed components do
# not fill its cells at the start, which `setup` reports and nothing else.
_whole_set_up(model, form; sealed) =
    @test_logs (:warn, r"the condensed components do not fill 200 of 200 cells") setup(
        _whole_heated_slab(model; sealed);
        use_ale = true,
        closure = :column,
        energy_state = form,
    )

# ============================================================================
# The open slab reaches its end
# ============================================================================

function _whole_reaches_its_end(model, form)
    prepared = _whole_set_up(model, form; sealed = false)
    solution = @test_logs min_level = Logging.Warn integrate(prepared)
    @test solution.retcode === :Success
    @test last(solution.t) == 1.0
    @test solution.outcome === :none
    @test solution.statistics.transport_rejections == 0
    return solution
end

if !_fast()
    @testset "the open gas slab moving reaches its end under each transport model: $(model), $(form) form" for model in
                                                                                                               _whole_models,
        form in _forms

        _whole_reaches_its_end(model, form)
    end
end

# ============================================================================
# The ledgers of the sealed slab
# ============================================================================

# The sealed slab under the conservation recorder, and the defects of its ledgers: the
# mass's and each gas's over the inventory at the start, since no gas crosses a face and
# the change of the whole mass is round-off, and the energy's over its throughput. The
# inventory form closes all of them, to what its linear solves leave of each step. The
# temperature form closes the mass and the air, which no reaction makes; its defects of the
# pyrolysis gas and of the energy are the integrator's.
function _whole_ledgers(model, form)
    prepared = _whole_set_up(model, form; sealed = true)
    recorder = ConservationRecorder()
    solution = @test_logs min_level = Logging.Warn integrate(prepared; callback = recorder)
    @test solution.retcode === :Success
    @test solution.outcome === :none
    @test recorder.steps == solution.statistics.accepted
    audit = conservation_audit(solution, recorder)
    species = gas_species_audit(solution, recorder).species
    defects = (;
        mass = abs(audit.mass.defect) / audit.mass.initial,
        map(s -> abs(s.defect) / s.initial, species)...,
        energy = abs(audit.energy.relative),
    )
    @test audit.mass.inflow == 0
    @test all(s -> s.escape == 0 && s.ingress == 0, species)
    # The pyrolysis makes gas and heat enters through the top: the ledgers have what to
    # balance.
    @test species.gas.production > 0
    @test audit.energy.inflow > 0
    @test defects.mass <= 1e-6
    @test defects.air <= 1e-6
    if form === :enthalpy
        @test defects.gas <= 1e-6
        @test defects.energy <= 1e-6
    end
    return (; solution, defects)
end

if !_fast()
    @testset "the recorder's ledgers close on the sealed gas slab moving: $(model), $(form) form" for model in
                                                                                                      _whole_models,
        form in _forms

        _whole_ledgers(model, form)
    end
end

# ============================================================================
# The slab whose grain lies along its rows
# ============================================================================

# The ratio of the conductances along and across the grain.
const _whole_RATIO = 1e2

# The slab, its grain along the rows, heated over the left half of its top alone, for two
# minutes from 300 K with its pores full of air. The top and both sides are open through
# films, the bottom closed. The heated half shrinks and its rows tilt; the heat flux falls
# from one half to the other over a few hundredths of the slab's length.
function _whole_oriented_slab(nx, nz)
    flux(x, t) = 5e4 / (1 + exp((x[1] - 0.02) / (0.04 * 0.03)))
    losses = RadiativeBC(T_inf = 300.0) + ConvectiveBC(h = 10.0, T_inf = 300.0)
    thermal = (
        top = RadiativeFluxBC(AtFace(flux)) + losses,
        bottom = AdiabaticBC(),
        left = losses,
        right = losses,
    )
    ρ_air = (1 - 500 / 1500) * 101325.0 * 0.029 / (8.31446261815324 * 300.0)
    film = MassTransferFilm(0.05 * 101325.0 * 0.02897 / (8.31446261815324 * 300.0))
    mass = (
        top = AmbientGasBC(_whole_air(); film),
        bottom = ImpermeableBC(),
        left = AmbientGasBC(_whole_air()),
        right = AmbientGasBC(_whole_air()),
    )
    return PyrolysisProblem(;
        mesh = _whole_mesh(nx, nz),
        material = _whole_wood(:darcy; ratio = _whole_RATIO),
        bc_set = BoundaryConditionSet(; thermal, mass),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0, x -> ρ_air],
        tspan = (0.0, 120.0),
        output_times = collect(0.0:1.0:120.0),
        orientation = grain_along(1; radial = 2),
    )
end

# The tilt of the rows of `topology` where its nodes stand at `x` [rad]: over the faces
# `across` its columns, the largest angle from a face's edge where its nodes stand at `x₀`
# to its edge at `x`.
function _whole_row_tilt(topology, across, x₀, x)
    return maximum(across) do f
        a, b = topology.faces[f].nodes
        e₀, e = x₀[b] - x₀[a], x[b] - x[a]
        atan(abs(e₀[1] * e[2] - e₀[2] * e[1]), dot(e₀, e))
    end
end

# The tilt of the rows at every output time of `solution`, from its snapshots.
function _whole_row_tilts(prepared, solution)
    topology = prepared.def.setup.topology
    start = prepared.ws.derived
    derive!(start, prepared.u0, prepared.def.layout, prepared.def.setup)
    across =
        row_faces(topology, start.geometry.node_position, start.geometry.face_normal).faces
    x₀ = snapshot(solution, 1).x
    return [
        _whole_row_tilt(topology, across, x₀, snapshot(solution, k).x) for
        k in eachindex(solution.t)
    ]
end

# The oriented slab starts with its flux along the mesh lines, for which `setup` has
# nothing to report, and reaches its end. Its rows tilt, and the direction of the flux
# leaves the lines by more than a fixed mesh is held to, which does not end the solve.
# What does is the share of a face's conductance along the grain that the two-point flux
# leaves out: with the grain convected along the rows it is the tangent of the angle
# between the face's normal and the line its flux is taken along, over the ratio of the
# conductances, and that angle is at most the rows' tilt.
function _whole_oriented_slab_solves(nx, nz, form)
    prepared = @test_logs setup(
        _whole_oriented_slab(nx, nz);
        use_ale = true,
        closure = :column,
        energy_state = form,
    )
    solution = @test_logs min_level = Logging.Warn integrate(prepared)
    @test solution.retcode === :Success
    @test last(solution.t) == 120.0
    @test solution.outcome === :none
    share = solution.gas.dropped_conductance
    @test length(share) == length(solution.t)
    @test all(isfinite, share)
    @test all(isfinite, solution.gas.orthogonality)
    @test maximum(solution.gas.orthogonality) > GAS_ORTHOGONALITY_TOLERANCE
    tilt = _whole_row_tilts(prepared, solution)
    @test maximum(share .- tan.(tilt) ./ _whole_RATIO) <= 1e-12
    # The solution reports the rows' tilt, read from the faces' normals.
    @test all(abs.(solution.extras.row_tilt .- tilt) .<= 1e-12 .* max.(tilt, 1e-3))
    return (; solution, tilt)
end

if !_fast()
    @testset "the oriented gas slab moves under the column closure and is never stopped: $(nx) × $(nz), $(form) form" for (
            nx,
            nz,
        ) in (
            (20, 10),
            (40, 20),
        ),
        form in _forms

        _whole_oriented_slab_solves(nx, nz, form)
    end
end
