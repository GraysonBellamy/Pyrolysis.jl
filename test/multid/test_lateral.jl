# A lateral shrinkage law on meshes of two dimensions: the sections it is refused on, each
# by its reason, and the plane it shrinks the others towards; the measure of the cross
# section a solution reports; the identities of a section under the law (its depth a
# state of the closed form `Θ₀ √(A/A₀)`, its cells' volumes changing at their strain
# rates, the multipliers of its column closure independent of its depth); a section beside
# a slip wall across its lateral axis, which shrinks towards the wall as half a section
# shrinks towards its middle; and what the cross-section area and its lateral rate add to
# the Jacobian and to the pore-closure margin.
using Test
using ForwardDiff
using LinearAlgebra
using SparseArrays
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: MeshGeometry
using Pyrolysis.Materials: is_gas, get_intrinsic_density
using Pyrolysis.States
using Pyrolysis.States: state_length
using Pyrolysis.Assembly: residual!
using Pyrolysis.Closures:
    PotentialClosure, LateralStretch, LateralShrinkage, consistent_multipliers
using Pyrolysis.ColoredJacobian
using Pyrolysis.ColoredJacobian: _held_unknowns
using Pyrolysis.Integration: Integration, setup, consistent_state!, DomainCheck
using Pyrolysis.Outputs: _snapshot_state

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lateral_law.jl"))

_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# ============================================================================
# The sections a law cannot move, and the plane it shrinks the others towards
# ============================================================================

const _LAW_HEIGHTS = lateral_heights(6)
const _LAW_WIDTHS = collect(range(0.0, 0.02; length = 5))
_law_slab(; options...) = box_mesh(_LAW_WIDTHS, _LAW_HEIGHTS; options...)
# The meridian sections: from the axis to 0.5 m, and the tube from its inner radius.
_law_meridian(; options...) =
    box_mesh(lateral_rings(2), _LAW_HEIGHTS; coordinates = Cylindrical(), options...)
_law_tube(; options...) = box_mesh(
    TUBE_INNER_RADIUS .+ lateral_rings(2),
    _LAW_HEIGHTS;
    coordinates = Cylindrical(),
    options...,
)
# The box's lines of nodes along its second axis stay along that axis, and its bottom
# and its top climb across it.
_law_climbing() = _law_slab(transform = x -> SVector(x[1], x[2] + 0.2 * x[1]))

# The cells of `mesh` as `cell_mesh` takes them, their columns declared as `columns`.
_law_redeclared(mesh, columns) = cell_mesh(
    mesh.positions,
    [cell.nodes for cell in mesh.topology.cells];
    columns,
    pinned = (:bottom,),
    tag = (i, k, s) -> ((:left, :right), (:bottom, :top))[k][s+1],
)

# `setup` of a section under the law on the moving `mesh`: `problem` holds the deck's
# own options, the rest are `setup`'s.
_law_setup(mesh; problem = (;), options...) =
    setup(lateral_section(mesh; problem...); use_ale = true, options...)

# A law of the form `a - b χ`: one type whatever its numbers.
_linear_law(a, b) = χ -> a - b * χ

# A line under a law in the coordinates `coordinates`, its temperature uniform.
_law_line(; coordinates = Planar(), law = lateral_law) = PyrolysisProblem(
    mesh = line_mesh(_LAW_HEIGHTS; coordinates),
    material = lateral_wood(; law),
    bc_set = BoundaryConditionSet(thermal = (top = lateral_top(), bottom = AdiabaticBC())),
    T_initial = z -> 600.0,
    ξ_initial = [z -> 450.0, z -> 15.0, z -> 0.5],
    tspan = (0.0, 1.0),
)

# The text of the `ArgumentError` that `f` throws; `"accepted"` where it throws none.
function _refusal_under_law(f)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        return e.msg
    end
    return "accepted"
end

# A hold written out as a vector reaches the closure through its own constructor alone:
# `setup` turns a wall's normal along an axis into the axis.
function _law_closure(held)
    topo = _law_slab().topology
    law = LateralShrinkage(lateral_wood(), topo.cross_section, 1.0)
    return PotentialClosure(
        topo;
        slip = (:bottom => held,),
        columns = true,
        lateral = LateralStretch(law, 1, 0.01, 0.5),
    )
end

# The sections a law cannot move: each case's name, the text it is refused by and the
# attempt.
function _refused_under_law()
    at_rest = PrescribedCorrection((x, t) -> zero(x))
    two(a, b) =
        "a lateral shrinkage law shrinks the section towards one plane across axis 1; " *
        ":$a and :$b hold it at two"
    radius(tag, r) =
        "a lateral shrinkage law shrinks a meridian section towards its axis of " *
        "revolution; :$tag holds it at the radius $r"
    not_normal(tag) =
        "a lateral shrinkage law needs every wall and symmetry plane normal to a " *
        "coordinate axis; :$tag is not"
    no_plane(tag) =
        "a lateral shrinkage law needs every wall and symmetry plane across axis 1 to " *
        "lie in one plane of it; the nodes of :$tag do not"
    outer, inner = lateral_rings(2)[end], TUBE_INNER_RADIUS
    needs_moving =
        "material wood has a lateral_shrinkage_law, which needs a moving mesh: " *
        "solve with use_ale = true"
    sheared = _law_slab(transform = x -> SVector(x[1] + 0.2 * x[2], x[2]))
    axial = [SVector(0.0, 1.0) for _ in _law_slab().positions]
    cube = box_mesh(_LAW_WIDTHS, _LAW_WIDTHS, _LAW_HEIGHTS)
    ring = annulus_mesh([0.01, 0.015, 0.02], 8)
    section = lateral_section(_law_slab())
    return (
        (
            "a box of hexahedra",
            "a lateral shrinkage law moves a mesh of quadrilaterals, not of hexahedra",
            () -> _law_setup(cube),
        ),
        (
            "a prescribed mesh velocity",
            "a lateral shrinkage law takes no prescribed mesh velocity",
            () -> _law_setup(_law_slab(); correction = at_rest),
        ),
        (
            "a prescribed mesh velocity, a closure named",
            "`closure` moves no node under a prescribed mesh velocity",
            () -> _law_setup(_law_slab(); correction = at_rest, closure = :column),
        ),
        (
            "the potential closure",
            "a lateral shrinkage law needs the column closure (closure = :column): under " *
            ":potential the lateral velocities are the norm's, not the law's",
            () -> _law_setup(_law_slab(); closure = :potential),
        ),
        (
            "columns declared node by node",
            "a lateral shrinkage law needs columns along a coordinate axis; the mesh " *
            "declares them node by node",
            () -> _law_setup(_law_redeclared(_law_slab(), axial)),
        ),
        (
            "a sheared box",
            "a lateral shrinkage law needs columns along a coordinate axis; the mesh " *
            "declares them node by node",
            () -> _law_setup(sheared),
        ),
        (
            "no columns declared",
            "a lateral shrinkage law needs columns along a coordinate axis; the mesh " *
            "declares none",
            () -> _law_setup(_law_redeclared(_law_slab(), nothing); closure = :column),
        ),
        (
            "an annulus, which has no columns",
            "a lateral shrinkage law needs columns along a coordinate axis; the mesh " *
            "declares none",
            () -> _law_setup(
                ring;
                problem = (; thermal = (outer = lateral_top(),)),
                closure = :column,
            ),
        ),
        (
            "radial columns on a meridian section",
            "a lateral shrinkage law on a meridian section needs its columns along the axis",
            () -> _law_setup(
                _law_tube(columns = 1, pinned = (:left,));
                problem = (; thermal = (right = lateral_top(),)),
            ),
        ),
        (
            "a symmetry plane oblique to the axes",
            not_normal(:bottom),
            () -> _law_setup(_law_climbing(); problem = (; symmetry = (:bottom,))),
        ),
        (
            "a wall oblique to the axes",
            not_normal(:bottom),
            () -> _law_setup(_law_climbing(); slip = (:bottom => :normal,)),
        ),
        (
            "two walls across the lateral axis",
            two(:left, :right),
            () -> _law_setup(_law_slab(); slip = (:left => 1, :right => 1)),
        ),
        (
            "two symmetry planes across the lateral axis",
            two(:left, :right),
            () -> _law_setup(_law_slab(); problem = (; symmetry = (:left, :right))),
        ),
        (
            "a symmetry plane and a wall on the other side",
            two(:right, :left),
            () -> _law_setup(
                _law_slab();
                problem = (; symmetry = (:left,)),
                slip = (:right => 1,),
            ),
        ),
        (
            "a side along the lateral axis held across it",
            no_plane(:top),
            () -> _law_setup(_law_slab(); slip = (:top => 1,)),
        ),
        (
            "an end of a meridian section held along its radius",
            no_plane(:top),
            () -> _law_setup(_law_meridian(); slip = (:top => 1,)),
        ),
        (
            "a wall on the outer side of a meridian section",
            radius(:right, outer),
            () -> _law_setup(_law_meridian(); slip = (:right => 1,)),
        ),
        (
            "a symmetry plane on the outer side of a meridian section",
            radius(:right, outer),
            () -> _law_setup(_law_meridian(); problem = (; symmetry = (:right,))),
        ),
        (
            "a wall on the inner side of the tube",
            radius(:left, inner),
            () -> _law_setup(_law_tube(); slip = (:left => 1,)),
        ),
        (
            "a wall on the outer side of the tube",
            radius(:right, inner + outer),
            () -> _law_setup(_law_tube(); slip = (:right => 1,)),
        ),
        (
            "a symmetry plane on the inner side of the tube",
            radius(:left, inner),
            () -> _law_setup(_law_tube(); problem = (; symmetry = (:left,))),
        ),
        (
            "a symmetry plane on the outer side of the tube",
            radius(:right, inner + outer),
            () -> _law_setup(_law_tube(); problem = (; symmetry = (:right,))),
        ),
        (
            "an oblique hold given to the closure itself",
            "a lateral shrinkage law needs every held direction to be a coordinate axis",
            () -> _law_closure(normalize(SVector(-0.2, 1.0))),
        ),
        ("a fixed line", needs_moving, () -> setup(_law_line(); use_ale = false)),
        ("a fixed section", needs_moving, () -> setup(section; use_ale = false)),
        (
            "a radial line",
            "a lateral shrinkage law needs planar coordinates",
            () -> setup(_law_line(coordinates = Cylindrical()); use_ale = true),
        ),
        (
            "a law that is not one at the start",
            "the lateral shrinkage law must equal one at zero conversion; law(0) = 1.1",
            () -> _law_setup(_law_slab(); problem = (; law = _linear_law(1.1, 0.3))),
        ),
        # Positive on [0, 1], negative before the end of the band the conversion is
        # clamped into.
        (
            "a law that is not positive on the clamped range",
            "the lateral shrinkage law must be positive and finite on [-0.001, 1.001]; " *
            "law(1.001)",
            () -> _law_setup(_law_slab(); problem = (; law = _linear_law(1.0, 0.9995))),
        ),
        (
            "a law that is not finite on the clamped range",
            "the lateral shrinkage law must be positive and finite on [-0.001, 1.001]; " *
            "law(-0.001)",
            () -> _law_setup(_law_slab(); problem = (; law = _linear_law(1.0, Inf))),
        ),
    )
end

@testset "a lateral shrinkage law is refused by name where it cannot move the section" begin
    for (name, text, attempt) in _refused_under_law()
        @testset "$name" begin
            @test occursin(text, _refusal_under_law(attempt))
        end
    end
    # The closure's own constructor takes the same hold along an axis.
    @test _law_closure(2).lateral isa LateralStretch
end

# The lateral stretch of a section's closure: its axis, the plane it shrinks towards and
# the share of the lateral rate the section does not resolve.
function _stretch_under_law(mesh; options...)
    (; axis, origin, unresolved) = _law_setup(mesh; options...).def.closure.lateral
    return (axis, origin, unresolved)
end

# The nodes of the faces tagged `tag`.
_nodes_of_tag(topo, tag) =
    unique(nd for f in boundary_faces(topo, tag) for nd in topo.faces[f].nodes)

# Each side across the slab's lateral axis with its coordinate, and each way to name it a
# wall across that axis.
const _LONE_WALLS = ((:left, 0.0), (:right, 0.02))
const _WALL_HOLDS = (1, :normal)

# A wall across the lateral axis holds the lateral coordinate of its nodes, so the one
# plane the section can shrink towards is the wall's.
@testset "a lone slip wall across the lateral axis gives the plane the section shrinks towards" begin
    mesh = _law_slab()
    for (tag, x_wall) in _LONE_WALLS, hold in _WALL_HOLDS
        @testset "$tag => $hold" begin
            nodes = _nodes_of_tag(mesh.topology, tag)
            @test all(nd -> mesh.positions[nd][1] == x_wall, nodes)
            for named in ((;), (; closure = :column))
                stretch = _stretch_under_law(mesh; slip = (tag => hold,), named...)
                @test stretch == (1, x_wall, 0.5)
            end
        end
    end
end

# The slab, its far side tagged `:lower` over its first three rows of cells and `:upper`
# over the others.
function _law_slab_of_two_walls()
    mesh = _law_slab()
    far(i) = (i - 1) ÷ (length(_LAW_WIDTHS) - 1) < 3 ? :lower : :upper
    return cell_mesh(
        mesh.positions,
        [cell.nodes for cell in mesh.topology.cells];
        columns = 2,
        pinned = (:bottom,),
        tag = (i, k, s) -> k == 2 ? (:bottom, :top)[s+1] : s == 0 ? :left : far(i),
    )
end

# The sections a law moves: each case's name, its mesh, its options and the closure's
# lateral stretch.
function _accepted_under_law()
    # A slab that starts off zero, whose sides' coordinates are no node height.
    aside = box_mesh(collect(range(0.03, 0.05; length = 5)), _LAW_HEIGHTS)
    lying = box_mesh(_LAW_HEIGHTS, _LAW_WIDTHS; columns = 1)
    lit = (; thermal = (right = lateral_top(),))
    left, right = (; symmetry = (:left,)), (; symmetry = (:right,))
    middle = (first(_LAW_WIDTHS) + last(_LAW_WIDTHS)) / 2
    return (
        (
            "a slab nothing holds across the lateral axis",
            _law_slab(),
            (;),
            (1, middle, 0.5),
        ),
        ("a symmetry plane", _law_slab(), (; problem = left), (1, 0.0, 0.5)),
        (
            "a symmetry plane with a wall on it",
            _law_slab(),
            (; problem = left, slip = (:left => 1,)),
            (1, 0.0, 0.5),
        ),
        (
            "a symmetry plane on the far side of a slab that starts off zero",
            aside,
            (; problem = right),
            (1, 0.05, 0.5),
        ),
        (
            "a wall along the columns' base",
            _law_slab(),
            (; slip = (:bottom => 2,)),
            (1, middle, 0.5),
        ),
        (
            "two walls in one plane",
            _law_slab_of_two_walls(),
            (; slip = (:lower => 1, :upper => 1)),
            (1, last(_LAW_WIDTHS), 0.5),
        ),
        ("columns along the first axis", lying, (; problem = lit), (2, middle, 0.5)),
        ("a meridian section from its axis", _law_meridian(), (;), (1, 0.0, 0.0)),
        ("a meridian section off its axis", _law_tube(), (;), (1, 0.0, 0.0)),
    )
end

@testset "a lateral shrinkage law is accepted, with the plane it shrinks towards" begin
    for (name, mesh, options, want) in _accepted_under_law()
        @testset "$name" begin
            @test _stretch_under_law(mesh; options...) == want
        end
    end
end

@testset "the walls a lateral shrinkage law reads are the slip holds as resolved" begin
    left = (; symmetry = (:left,))
    @test _stretch_under_law(_law_slab(); problem = left, slip = (:left => :normal,)) ==
          (1, 0.0, 0.5)
    # A wall written as a vector is no hold, whatever the law.
    @test occursin(
        "the slip wall :left holds `[-1.0, 0.0]`: a slip wall holds a component `k` or " *
        "`:normal`, the normal every face of the tag shares, and no vector written out",
        _refusal_under_law(
            () -> _law_setup(_law_slab(); problem = left, slip = (:left => [-1.0, 0.0],)),
        ),
    )
end

# A wall across the lateral axis gives the plane, or is refused because no plane suits
# every hold: no section is refused for a wall that lies off the plane.
@testset "no input raises the refusal of a wall off the plane" begin
    refused = [_refusal_under_law(attempt) for (_, _, attempt) in _refused_under_law()]
    @test !any(message -> occursin("off the plane", message), refused)
    accepted = [(mesh, options) for (_, mesh, options, _) in _accepted_under_law()]
    for (tag, _) in _LONE_WALLS, hold in _WALL_HOLDS
        push!(accepted, (_law_slab(), (; slip = (tag => hold,))))
    end
    @test all(accepted) do (mesh, options)
        _refusal_under_law(() -> _law_setup(mesh; options...)) == "accepted"
    end
end

# ============================================================================
# The measure a solution reports
# ============================================================================

const _LAW_RELTOL = 1e-6
const _LAW_TIMES = collect(0.0:0.2:1.0)
const _LAW_DEPTHS = (1.0, 0.05)
_law_solve(problem; options...) =
    solve(problem; reltol = _LAW_RELTOL, saveat = _LAW_TIMES, options...)

# The series of the measure, and each snapshot's own.
_reported_measures(sol) = sol.extras.cross_section_area_history
_snapshot_measures(sol) =
    [snapshot(sol, k).cross_section for k in eachindex(snapshot_times(sol))]
# The area unknown of every saved state of a section under a law.
function _saved_areas(sol)
    row = area_index(sol.definition.layout)
    return [_snapshot_state(sol.snapshots, k)[row] for k in eachindex(snapshot_times(sol))]
end

function _slab_reports_its_depth(Θ₀)
    sol = _law_solve(lateral_section(_law_slab(cross_section = Θ₀)); use_ale = true)
    line = _law_solve(lateral_line(_LAW_HEIGHTS); use_ale = true)
    @test sol.retcode === line.retcode === :Success
    @test snapshot_times(sol) == line.t == _LAW_TIMES
    depth, A = _reported_measures(sol), _saved_areas(sol)
    @test length(depth) == length(_LAW_TIMES)
    # The depth is the root of the law's ratio, neither the area nor the mesh's depth.
    closed = Θ₀ .* sqrt.(A ./ Θ₀)
    @test maximum(abs.(depth .- closed) ./ closed) <= 1e-14
    @test depth[1] == Θ₀
    @test all(k -> A[k] < A[k-1], 2:length(A))
    @test all(k -> depth[k] != A[k] && depth[k] != Θ₀, 2:length(A))
    @test _snapshot_measures(sol) == depth
    # The line under the law: its own area moves, and its root is the slab's depth.
    area = _reported_measures(line)
    A₀ = line.problem.mesh.topology.cross_section
    @test _snapshot_measures(line) == area
    @test all(k -> area[k] < area[k-1], 2:length(area))
    difference = maximum(abs, depth ./ Θ₀ .- sqrt.(area ./ A₀))
    @info "the depth a slab reports under a lateral shrinkage law" Θ₀ ratio = A[end] / Θ₀ from_line =
        difference
    @test difference <= 1e2 * _LAW_RELTOL
end

function _meridian_reports_its_angle()
    sol = _law_solve(lateral_section(_law_meridian()); use_ale = true)
    @test sol.retcode === :Success
    angle = sol.definition.setup.topology.cross_section
    A = _saved_areas(sol)
    @info "the area unknown of a meridian section under a lateral shrinkage law" ratio =
        A[end] / angle
    @test A[end] / angle < 1 - 1e-3
    @test all(==(angle), _reported_measures(sol))
    @test _snapshot_measures(sol) == _reported_measures(sol)
end

function _fixed_sections_report_their_mesh()
    for (mesh, measure) in ((_law_slab(cross_section = 0.5), 0.5), (_law_meridian(), 2π))
        sol = _law_solve(lateral_section(mesh; law = nothing))
        @test sol.retcode === :Success
        @test length(_reported_measures(sol)) == length(_LAW_TIMES)
        @test all(==(measure), _reported_measures(sol))
        @test _snapshot_measures(sol) == _reported_measures(sol)
    end
end

@testset "a solution under a lateral shrinkage law reports the measure in force: a slab $(Θ₀) m deep and its line" for Θ₀ in
                                                                                                                       _LAW_DEPTHS

    _slab_reports_its_depth(Θ₀)
end

@testset "a solution under a lateral shrinkage law reports the measure in force: a meridian section's wedge angle" begin
    _meridian_reports_its_angle()
end

@testset "a solution without a lateral shrinkage law reports the measure of its mesh" begin
    _fast() || _fixed_sections_report_their_mesh()
end

# ============================================================================
# The identities of a section under the law
# ============================================================================

const _LAW_FORMS = (:temperature, :enthalpy)

# The solids fill 0.87 to 0.99 of each cell, which `setup` warns of on a moving mesh.
_moving_under_law(problem; kwargs...) =
    @test_logs (:warn, r"do not fill") match_mode = :any setup(
        problem;
        use_ale = true,
        kwargs...,
    )

# The consistent state of the line and its lift to the section, both evaluated: their
# derived states and contributions are those of the state after it. Returns the
# section's residual.
function _evaluate_line_and_section(u, @nospecialize(cp1), @nospecialize(cp2), member)
    u1 = consistent_state!(copy(u), cp1.def, cp1.ws, 0.5)
    u2 = lateral_lift(u1, cp1, cp2, member)
    consistent_state!(u2, cp2.def, cp2.ws, 0.5)
    residual!(similar(u1), u1, cp1.def, 0.5, cp1.ws)
    d2 = similar(u2)
    residual!(d2, u2, cp2.def, 0.5, cp2.ws)
    return d2
end

# The slab of `lateral_members` at the depth `Θ₀`, each copy's volume `Θ₀` times the
# line's, whose cross section is 1 m².
function _slab_at_depth(N, M, Θ₀)
    (; line, x, a, origin) = lateral_members(:slab, N, M)
    section = lateral_section(box_mesh(x, lateral_heights(N); cross_section = Θ₀))
    return (; line, section, x, a = Θ₀ .* a, origin)
end

# The area of a quadrilateral from its corners `p`, the first axis fastest: the shoelace
# formula, half the cross product of its diagonals.
function _quadrilateral_area(p)
    a, b = p[4] - p[1], p[3] - p[2]
    return (a[1] * b[2] - a[2] * b[1]) / 2
end

# Every cell's volume is its quadrilateral's area times the depth the law gives, and
# its concentrations are its line cell's.
function _depth_follows_law(M, Θ₀)
    member = _slab_at_depth(8, M, Θ₀)
    cp1, cp2 = _moving_under_law(member.line), _moving_under_law(member.section)
    topo = cp2.def.setup.topology
    @test topo.cross_section == Θ₀
    _evaluate_line_and_section(lateral_states(cp1).mixed, cp1, cp2, member)
    ds1, ds2 = cp1.ws.derived, cp2.ws.derived
    ratio = ds2.A[] / Θ₀
    @test round(ratio; digits = 3) == 0.873
    volume = maximum(1:n_cells(topo)) do i
        p = [ds2.geometry.node_position[nd] for nd in topo.cells[i].nodes]
        V = _quadrilateral_area(p) * Θ₀ * sqrt(ratio)
        abs(ds2.geometry.cell_volume[i] - V) / V
    end
    concentration = maximum(
        abs(ds2.ξ[j, c+(l-1)*M] - ds1.ξ[j, l]) / ds1.ξ[j, l] for j = 1:3, l = 1:8, c = 1:M
    )
    @test volume <= 1e-13
    @test concentration <= 1e-12
    return (; M, volume, concentration)
end

@testset "the depth of a section under a lateral shrinkage law is a state: $(Θ₀) m deep at the start" for Θ₀ in
                                                                                                          (
    1.0,
    0.05,
)
    differences = map(M -> _depth_follows_law(M, Θ₀), (1, 2, 4))
    @info "cell volumes and concentrations of the slab $(Θ₀) m deep" differences
end

# The rates of change of the cells' volumes along the state's own motion, every node at
# its derived velocity and the area at the lateral rate, by forward differentiation of
# the geometry.
function _cell_volume_rates(ds, topo)
    x, w, A, θ_A = ds.x, ds.w, ds.A[], ds.θ_A[]
    return ForwardDiff.derivative(0.0) do τ
        g = MeshGeometry{typeof(τ)}(topo)
        geometry!(g, x .+ τ .* w, lateral_measure(topo, A * (1 + τ * θ_A)), topo)
        g.cell_volume
    end
end

# At a consistent state each cell's volume changes at its strain rate times its volume,
# and each multiplier row, the same balance as the closure forms it, is zero: both to
# round-off of the largest of those rates.
function _volumes_follow_strain_rates(u, @nospecialize(cp1), @nospecialize(cp2), member)
    d = _evaluate_line_and_section(u, cp1, cp2, member)
    L, topo, ds = cp2.def.layout, cp2.def.setup.topology, cp2.ws.derived
    @test ds.A[] < topo.cross_section && ds.θ_A[] < 0
    expected = cp2.ws.contributions.θ .* ds.geometry.cell_volume
    scale = maximum(abs, expected)
    rate = maximum(abs, _cell_volume_rates(ds, topo) .- expected) / scale
    row = maximum(i -> abs(d[multiplier_index(L, i)]), 1:n_cells(L)) / scale
    @test rate <= 1e-12
    @test row <= 1e-12
    return (; rate, row)
end

@testset "the cell volumes of a section under a lateral shrinkage law change at their strain rates: $(geometry), $(energy) form" for geometry in
                                                                                                                                     (
        :slab,
        :meridian,
        :tube,
    ),
    energy in _LAW_FORMS

    member = lateral_members(geometry, 8, 4)
    cp1 = _moving_under_law(member.line; energy_state = energy)
    cp2 = _moving_under_law(member.section; energy_state = energy)
    differences = map(lateral_states(cp1)) do u
        _volumes_follow_strain_rates(u, cp1, cp2, member)
    end
    @info "cell volume rates and multiplier rows ($geometry, $energy form)" differences
end

# The consistent multipliers of a slab of 4 × 4 cells of depth `Θ₀`, its nodes moved
# along their columns, at strain rates that differ from cell to cell and, under a law,
# at the cross section `ratio` times its start and one lateral rate.
function _multipliers_of_slab(Θ₀, law; ratio = 1.0)
    grid(L) = collect(range(0.0, L; length = 5))
    mesh = box_mesh(grid(0.02), grid(0.01); cross_section = Θ₀)
    (; def, ws, u0) = _moving_under_law(lateral_section(mesh; law))
    L, topo = def.layout, def.setup.topology
    u = copy(u0)
    for nd = 1:n_nodes(L)
        u[position_index(L, nd, 2)] *= 1 + 0.02 * sin(nd)
    end
    if law !== nothing
        u[area_index(L)] = ratio * Θ₀
        u[lateral_rate_index(L)] = -0.05
    end
    derive!(ws.derived, u, L, def.setup)
    ws.contributions.θ .= [-0.3 * (1 + 0.5 * sin(3i)) for i = 1:n_cells(L)]
    return consistent_multipliers(def.closure, ws.contributions, ws.derived, topo)
end

# The sweep vectors, the corner volumes and the volumes of a section each carry its
# depth once, so its balances give the same multipliers, unscaled, at every depth.
@testset "the consistent multipliers of a section do not depend on its depth" begin
    members = (;
        depths = (_multipliers_of_slab(1.0, nothing), _multipliers_of_slab(0.05, nothing)),
        areas = (
            _multipliers_of_slab(1.0, lateral_law),
            _multipliers_of_slab(1.0, lateral_law; ratio = 0.9^2),
        ),
    )
    differences = map(members) do (φ, other)
        maximum(abs, other .- φ) / maximum(abs, φ)
    end
    @info "the multipliers at two depths, without a law and under one" differences
    @test differences.depths <= 1e-12
    @test differences.areas <= 1e-12
end

# ============================================================================
# A section beside a slip wall across its lateral axis
# ============================================================================

# The slab, its side `:right` a slip wall, at 0.02 m.
_slab_beside_wall(energy) = _moving_under_law(
    lateral_section(_law_slab());
    energy_state = energy,
    slip = (:right => 1,),
)

# The states of the slab beside its wall, all with a nonzero lateral rate: the three of
# `lateral_states`, each consistent, and each with every node off the wall, the area and
# the lateral rate moved.
function _states_beside_wall(@nospecialize(cp))
    L = cp.def.layout
    wall = _nodes_of_tag(cp.def.setup.topology, :right)
    states = Pair{String,Vector{Float64}}[]
    for (name, u) in pairs(lateral_states(cp))
        consistent = consistent_state!(copy(u), cp.def, cp.ws, 0.5)
        moved = copy(consistent)
        for nd in setdiff(1:n_nodes(L), wall)
            moved[position_index(L, nd, 1)] += 2e-4 * sin(nd + 1)
            moved[position_index(L, nd, 2)] += 5e-5 * sin(nd + 2)
        end
        moved[area_index(L)] *= 1.01
        moved[lateral_rate_index(L)] += 2e-4
        push!(states, "$name, consistent" => consistent, "$name, moved" => moved)
    end
    return states
end

# The residual at `u`, whose derived node velocities `cp.ws.derived.w` then holds.
function _residual_under_law(@nospecialize(cp), u)
    d = similar(u)
    residual!(d, u, cp.def, 0.5, cp.ws)
    return d
end

# The lateral velocity of every node at the latest evaluation of `cp`.
_lateral_velocities(@nospecialize(cp)) = cp.ws.derived.w[1:2:end]

function _wall_keeps_its_place(energy)
    cp = _slab_beside_wall(energy)
    L = cp.def.layout
    wall = _nodes_of_tag(cp.def.setup.topology, :right)
    @test length(wall) == length(_LAW_HEIGHTS)
    for (name, u) in _states_beside_wall(cp)
        @testset "$name" begin
            d = _residual_under_law(cp, u)
            w = _lateral_velocities(cp)
            @test u[lateral_rate_index(L)] != 0
            @test all(nd -> iszero(w[nd]), wall)
            @test all(nd -> iszero(d[position_index(L, nd, 1)]), wall)
            @test all(nd -> !iszero(w[nd]), setdiff(1:n_nodes(L), wall))
        end
    end
end

function _velocities_stretch_about_wall(energy)
    cp = _slab_beside_wall(energy)
    L, x_wall = cp.def.layout, last(_LAW_WIDTHS)
    differences = map(_states_beside_wall(cp)) do (name, u)
        _residual_under_law(cp, u)
        x = [u[position_index(L, nd, 1)] for nd = 1:n_nodes(L)]
        law = (x .- x_wall) .* (u[lateral_rate_index(L)] / 2)
        difference = maximum(abs, _lateral_velocities(cp) .- law) / maximum(abs, law)
        @testset "$name" begin
            @test difference <= 1e-12
        end
        difference
    end
    @info "the lateral velocities beside a slip wall against the law's stretch about it, $energy form" largest =
        maximum(differences)
end

@testset "the lateral velocity beside a slip wall is the law's stretch about the wall: $(energy) form" for energy in
                                                                                                           _LAW_FORMS

    _velocities_stretch_about_wall(energy)
end

# Half a slab of `2M` columns, 1 cm of its 2 cm, and the whole slab. The half's nodes are
# the first `M + 1` lines of the whole's in every bit.
const _HALF_WIDTH = 0.01
function _half_and_whole_meshes(N, M)
    z, half = lateral_heights(N), _HALF_WIDTH .* (M == 1 ? [0.0, 1.0] : [0.0, 0.6, 1.0])
    whole = vcat(half, 2 * _HALF_WIDTH .- half[M:-1:1])
    return (; half = box_mesh(whole[1:(M+1)], z), whole = box_mesh(whole, z))
end

# The top heated unevenly across the width, evenly about the middle of the whole, and the
# film that cools each outer side.
function _uneven_heating()
    flux(x, t) = 5e4 * (1 + 0.3 * cos(π * x[1] / _HALF_WIDTH))
    return (; top = lateral_top(AtFace(flux)), side = ConvectiveBC(h = 15.0, T_inf = 300.0))
end

# Both under the uneven heating. The half has a slip wall, `slip = (:right => 1,)`, in the
# place of the middle of the whole, which nothing holds across its lateral axis and which
# shrinks towards that middle.
function _half_and_whole(N, M; tspan = (0.0, 1.0))
    meshes, (; top, side) = _half_and_whole_meshes(N, M), _uneven_heating()
    half = lateral_section(meshes.half; tspan, thermal = (top = top, left = side))
    whole = lateral_section(
        meshes.whole;
        tspan,
        thermal = (top = top, left = side, right = side),
    )
    return (; half, whole)
end

# The cell in row `l` and column `c`, and the node at height `b` on the line `a` of nodes,
# of a slab of `M` columns.
_slab_cell(M, l, c) = c + (l - 1) * M
_slab_node(M, b, a) = a + (b - 1) * (M + 1)

# A state of the half as the whole's: each cell's unknowns in the cell itself and in its
# mirror image across the wall, each node's position and, its distance from the wall
# reversed, its mirror image's; the area and its rate the same.
function _mirrored_across_wall(u, @nospecialize(half), @nospecialize(whole), N, M)
    L1, L2 = half.def.layout, whole.def.layout
    v = zeros(state_length(L2))
    for l = 1:N, c = 1:M, image in (c, 2M + 1 - c)
        i, j = _slab_cell(M, l, c), _slab_cell(2M, l, image)
        for k = 1:n_components(L1)
            v[mass_index(L2, j, k)] = u[mass_index(L1, i, k)]
        end
        for k = 1:2
            v[history_index(L2, j, k)] = u[history_index(L1, i, k)]
        end
        v[energy_index(L2, j)] = u[energy_index(L1, i)]
        v[multiplier_index(L2, j)] = u[multiplier_index(L1, i)]
    end
    for b = 1:(N+1), a = 1:(M+1)
        x, z = (u[position_index(L1, _slab_node(M, b, a), k)] for k = 1:2)
        for (line, x_image) in ((2M + 2 - a, 2 * _HALF_WIDTH - x), (a, x))
            nd = _slab_node(2M, b, line)
            v[position_index(L2, nd, 1)] = x_image
            v[position_index(L2, nd, 2)] = z
        end
    end
    v[area_index(L2)] = u[area_index(L1)]
    v[lateral_rate_index(L2)] = u[lateral_rate_index(L1)]
    return v
end

# The consistent state of the half with the fields of `u`, each cell up to 20 K hotter or
# cooler with its distance from the wall, and its lines of nodes stretched about the wall
# as the area asks. Its rows of nodes are level: to the heat conduction a slip wall is an
# insulated side, across which a cell's gradient fit takes no mirror image, and on level
# rows no face's flux reads a fit.
function _uneven_half(u, @nospecialize(half))
    L, s = half.def.layout, half.def.setup
    v = consistent_state!(copy(u), half.def, half.ws, 0.5)
    ds = half.ws.derived
    T, x = copy(ds.T), [center[1] for center in ds.geometry.cell_center]
    λ = sqrt(v[area_index(L)] / s.topology.cross_section)
    for i = 1:n_cells(L)
        m = ntuple(j -> v[mass_index(L, i, j)], n_components(L))
        hotter = T[i] + 20.0 * cos(π * x[i] / _HALF_WIDTH)
        v[energy_index(L, i)] = energy_state_value(energy_state(L), s, hotter, m, i)
    end
    for nd = 1:n_nodes(L)
        row = position_index(L, nd, 1)
        v[row] = _HALF_WIDTH + (v[row] - _HALF_WIDTH) * λ
    end
    return consistent_state!(v, half.def, half.ws, 0.5)
end

# The largest difference of the (half, whole) pairs of a row kind over the kind's scale,
# its largest row on the half or `floor` where that is larger.
function _kind_difference(pairs; floor = 0.0)
    difference = maximum(q -> abs(q[1] - q[2]), pairs)
    return iszero(difference) ? 0.0 : difference / max(maximum(abs ∘ first, pairs), floor)
end

# Every row of the half at `u` against the whole's row of the same cell or node at `v`,
# within 1e-12 of its kind's scale: at least the largest volume change rate for a
# multiplier row, a thousandth for the area row, taken as the ratio `A/A₀`, and the lateral
# rate for its own row. Returns the largest difference of each kind.
function _half_has_whole_rows(@nospecialize(half), @nospecialize(whole), u, v, N, M)
    L1, L2 = half.def.layout, whole.def.layout
    d1, d2 = _residual_under_law(half, u), _residual_under_law(whole, v)
    @test all(isfinite, d1) && all(isfinite, d2)
    cells(index) = [
        (d1[index(L1, _slab_cell(M, l, c))], d2[index(L2, _slab_cell(2M, l, c))]) for
        l = 1:N for c = 1:M
    ]
    nodes(k) = [
        (
            d1[position_index(L1, _slab_node(M, b, a), k)],
            d2[position_index(L2, _slab_node(2M, b, a), k)],
        ) for b = 1:(N+1) for a = 1:(M+1)
    ]
    area(d, @nospecialize(cp)) =
        d[area_index(cp.def.layout)] / cp.def.setup.topology.cross_section
    rate(d, L) = d[lateral_rate_index(L)]
    θV = maximum(abs, half.ws.contributions.θ .* half.ws.derived.V_eval)
    θ_A = abs(u[lateral_rate_index(L1)])
    differences = (;
        mass = maximum(
            j -> _kind_difference(cells((L, i) -> mass_index(L, i, j))),
            1:n_components(L1),
        ),
        energy = _kind_difference(cells(energy_index)),
        history = maximum(
            k -> _kind_difference(cells((L, i) -> history_index(L, i, k))),
            1:2,
        ),
        multiplier = _kind_difference(cells(multiplier_index); floor = θV),
        lateral = _kind_difference(nodes(1)),
        height = _kind_difference(nodes(2)),
        area = _kind_difference([(area(d1, half), area(d2, whole))]; floor = 1e-3),
        rate = _kind_difference([(rate(d1, L1), rate(d2, L2))]; floor = θ_A),
    )
    for difference in differences
        @test difference <= 1e-12
    end
    return differences
end

# The half against the whole at three states of uneven temperature and conversion: at the
# consistent state of each side, and with the area 1 % and the lateral rate 2e-4 1/s off
# their rows' values and the multipliers off the consistent ones.
function _half_against_whole(M, energy)
    N = 8
    problems = _half_and_whole(N, M)
    half = _moving_under_law(problems.half; energy_state = energy, slip = (:right => 1,))
    whole = _moving_under_law(problems.whole; energy_state = energy)
    nodes, lines = problems.half.mesh.positions, problems.whole.mesh.positions
    @test all(
        nodes[_slab_node(M, b, a)] === lines[_slab_node(2M, b, a)] for b = 1:(N+1) for
        a = 1:(M+1)
    )
    @test half.def.closure.lateral.origin == whole.def.closure.lateral.origin == _HALF_WIDTH
    L = half.def.layout
    differences = NamedTuple[]
    for (name, fields) in pairs(lateral_states(half))
        u = _uneven_half(fields, half)
        v = _mirrored_across_wall(u, half, whole, N, M)
        consistent_state!(v, whole.def, whole.ws, 0.5)
        off = copy(u)
        off[area_index(L)] *= 1.01
        off[lateral_rate_index(L)] += 2e-4
        for i = 1:n_cells(L)
            off[multiplier_index(L, i)] *= 1 + 0.2 * sin(i)
        end
        w = _mirrored_across_wall(off, half, whole, N, M)
        @testset "$name, consistent" begin
            push!(differences, _half_has_whole_rows(half, whole, u, v, N, M))
        end
        @testset "$name, off the consistent state" begin
            push!(differences, _half_has_whole_rows(half, whole, off, w, N, M))
        end
    end
    return reduce((a, b) -> map(max, a, b), differences)
end

@testset "a half slab beside its slip wall has the full slab's rows: $(energy) form" for energy in
                                                                                         _LAW_FORMS

    largest = map(M -> _half_against_whole(M, energy), (M1 = 1, M2 = 2))
    @info "the rows of a half slab beside its slip wall against the full slab's, $energy form" largest...
end

# The slabs after integration: 20 rows, the half 2 columns wide, over a minute, with
# outputs every 5 s.
const _WALL_TIMES = collect(0.0:5.0:60.0)
const _WALL_TSPAN = (0.0, 60.0)
_solve_beside_wall(problem, energy, reltol; options...) = solve(
    problem;
    use_ale = true,
    energy_state = energy,
    reltol,
    dt = 0.1,
    saveat = _WALL_TIMES,
    options...,
)

# The lone wall under the uneven heating, at two relative tolerances: every node of the
# wall stays within `1e2 · reltol` of the half's width from the wall's plane. The rows of
# these coordinates are zero in every bit; a linear solve need not return a zero in every
# bit for them, and an output between two steps is interpolated, which rounds even a
# coordinate at rest.
function _wall_after_integration(energy)
    problem = _half_and_whole(20, 2; tspan = _WALL_TSPAN).half
    wall = _nodes_of_tag(problem.mesh.topology, :right)
    off = map((1e-6, 1e-8)) do reltol
        sol = _solve_beside_wall(problem, energy, reltol; slip = (:right => 1,))
        @test sol.retcode === :Success
        @test snapshot_times(sol) == _WALL_TIMES
        areas = _saved_areas(sol)
        @test last(areas) < first(areas)
        largest = maximum(eachindex(_WALL_TIMES)) do k
            x = snapshot(sol, k).x
            maximum(nd -> abs(x[nd][1] - _HALF_WIDTH), wall)
        end
        @test largest <= 1e2 * reltol * _HALF_WIDTH
        largest
    end
    @info "the wall's nodes off its plane after a minute [m], $energy form, reltol 1e-6 and 1e-8" off fall =
        off[1] / off[2]
end

@testset "a slip wall's nodes keep their place under a lateral shrinkage law: $(energy) form" for energy in
                                                                                                  _LAW_FORMS

    _wall_keeps_its_place(energy)
    @testset "after integration" begin
        _fast() || _wall_after_integration(energy)
    end
end

# The largest differences of the half from the whole over the output times: the
# temperature of a cell from that of its own cell and of its mirror image, a node's
# lateral coordinate and height, and `A/A₀`.
function _half_differences(@nospecialize(half), @nospecialize(whole), N, M)
    T, lateral, height = 0.0, 0.0, 0.0
    for k in eachindex(_WALL_TIMES)
        a, b = snapshot(half, k), snapshot(whole, k)
        for l = 1:N, c = 1:M, image in (c, 2M + 1 - c)
            T = max(T, abs(a.T[_slab_cell(M, l, c)] - b.T[_slab_cell(2M, l, image)]))
        end
        for row = 1:(N+1), line = 1:(M+1)
            difference = a.x[_slab_node(M, row, line)] - b.x[_slab_node(2M, row, line)]
            lateral, height =
                max(lateral, abs(difference[1])), max(height, abs(difference[2]))
        end
    end
    ratio(@nospecialize(sol)) =
        _saved_areas(sol) ./ sol.definition.setup.topology.cross_section
    return (; T, lateral, height, area = maximum(abs, ratio(half) .- ratio(whole)))
end

# The half beside its slip wall against the whole at two relative tolerances. The two take
# different steps, so each difference is bounded from the tolerance: a temperature within
# `1e3 · reltol` K, a position within `1e2 · reltol` of the whole's extent along that
# coordinate at the start, and `A/A₀` within `1e2 · reltol`.
function _half_follows_whole(half, whole, energy)
    differences = map((1e-6, 1e-8)) do reltol
        a = _solve_beside_wall(half, energy, reltol; slip = (:right => 1,))
        b = _solve_beside_wall(whole, energy, reltol)
        @test a.retcode === b.retcode === :Success
        @test snapshot_times(a) == snapshot_times(b) == _WALL_TIMES
        d = _half_differences(a, b, 20, 2)
        @test d.T <= 1e3 * reltol
        @test d.lateral <= 1e2 * reltol * 2 * _HALF_WIDTH
        @test d.height <= 1e2 * reltol * 0.01
        @test d.area <= 1e2 * reltol
        d
    end
    return (; coarse = differences[1], fine = differences[2], fall = map(/, differences...))
end

# A lone wall under a flux uniform across the width, no film on the sides: the rows of
# nodes stay level, on which an insulated side conducts as the middle of the whole does.
function _lone_wall_follows_whole(energy)
    slabs = map(_half_and_whole_meshes(20, 2)) do mesh
        lateral_section(mesh; tspan = _WALL_TSPAN)
    end
    differences = _half_follows_whole(slabs.half, slabs.whole, energy)
    @info "a half slab beside its slip wall against the full slab after a minute, $energy form, reltol 1e-6 and 1e-8" differences...
end

@testset "a half slab beside its slip wall follows the full slab after integration: $(energy) form" for energy in
                                                                                                        _LAW_FORMS

    _fast() || _lone_wall_follows_whole(energy)
end

# The uneven heating tilts the rows of nodes, on which a flux reads the cells' gradient
# fits: beside a wall declared a symmetry plane as well they take the mirror image of the
# cell, as the whole's do at its middle.
function _wall_on_symmetry_plane_follows_whole(energy)
    (; top, side) = _uneven_heating()
    half = lateral_section(
        _half_and_whole_meshes(20, 2).half;
        tspan = _WALL_TSPAN,
        thermal = (top = top, left = side),
        symmetry = (:right,),
    )
    whole = _half_and_whole(20, 2; tspan = _WALL_TSPAN).whole
    differences = _half_follows_whole(half, whole, energy)
    @info "a half slab beside a slip wall on its symmetry plane against the full slab after a minute, $energy form, reltol 1e-6 and 1e-8" differences...
end

@testset "a half slab beside a slip wall on its symmetry plane follows the full slab under a flux that varies across the width: $(energy) form" for energy in
                                                                                                                                                    _LAW_FORMS

    _fast() || _wall_on_symmetry_plane_follows_whole(energy)
end

# ============================================================================
# The cross-section area and its lateral rate in the Jacobian and in the margin
# ============================================================================

# A section of 4 × 4 cells, 2 cm by 1 cm, its columns along the second axis.
_lattice_under_law(; options...) =
    box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 5); options...)

# The charring wood under the law on `mesh`, hotter along both axes and heated on two
# sides, so that no two columns are alike.
_uneven_section_under_law(mesh) = PyrolysisProblem(
    mesh = mesh,
    material = lateral_wood(),
    bc_set = BoundaryConditionSet(thermal = (top = lateral_top(), right = lateral_top())),
    T_initial = x -> 600.0 + 2e4 * x[2] + 3e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 2.0),
)

# Every cell hot, partly converted and at its own temperature and conversion; the area,
# its rate and the closure's unknowns those of the state.
function _hot_state_under_law(cp)
    L, s = cp.def.layout, cp.def.setup
    u = copy(cp.u0)
    for i = 1:n_cells(L)
        m = (300.0, 40.0, 1.0) .* s.reference.volume[i]
        for j in eachindex(m)
            u[mass_index(L, i, j)] = m[j]
        end
        u[energy_index(L, i)] =
            energy_state_value(energy_state(L), s, 850.0 + 20.0 * sin(i), m, i)
        u[history_index(L, i, 1)] = (0.4 + 0.1 * sin(i)) * u[history_index(L, i, 2)]
    end
    return consistent_state!(u, cp.def, cp.ws, 0.5)
end

# ============================================================================
# The colored Jacobian against dense automatic differentiation
# ============================================================================

# States a Newton iterate may reach and no solution does, the multipliers a smooth
# nonzero field so that the relative fluxes carry something: an area and a lateral
# rate off their rows; collapsed faces, flattened, inverted and folded cells; a cell
# without mass; and on a meridian section a cell on the axis whose outer edge lies on
# it and a node at a negative radius.
function _trial_states_under_law(cp)
    L, topo = cp.def.layout, cp.def.setup.topology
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
    off_the_law = copy(base)
    off_the_law[area_index(L)] *= 0.8
    off_the_law[lateral_rate_index(L)] -= 0.05
    # Cell 5 begins the second row: on a meridian section it lies on the axis.
    emptied = copy(base)
    for j = 1:n_components(L)
        emptied[mass_index(L, 5, j)] = -1e-3 * cp.u0[mass_index(L, 5, j)]
    end
    states = [
        "a stirred start" => base,
        "an area and a lateral rate off their rows" => off_the_law,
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
    topo isa MeridianTopology || return states
    push!(
        states,
        "a cell on the axis whose outer edge lies on the axis" =>
            moved(node(2, 3) => P(1, 3), node(2, 4) => P(1, 4)),
        "a node at a negative radius" =>
            moved(node(3, 3) => SVector(-0.2 * P(3, 3)[1], P(3, 3)[2])),
    )
    return states
end

# The largest difference of two matrices' entries, each over the larger of the entry
# and its row's largest, and whether all are within 1e-12.
function _entry_differences(J, J_ref)
    compared = compare_entries(Matrix(J), Matrix(J_ref); rtol = 1e-12)
    return compared.passed, 1e-12 * compared.worst_ratio
end

function _jacobian_under_law(name, mesh, energy, deformation)
    problem = _uneven_section_under_law(mesh)
    cp = setup(problem; use_ale = true, energy_state = energy, deformation)
    def, ws, cj, L = cp.def, cp.ws, cp.jacobian, cp.def.layout
    topo = def.setup.topology
    @test has_chi(L)
    @test has_deformation(L) == deformation

    # The closure holds the heights of the five nodes of the pinned base and no other
    # coordinate. A node's lateral coordinate is the law's to move, the base's too, so
    # none is held: on a meridian section neither are the radii of the five nodes on
    # the axis, whose stretch about the axis is zero by their radius.
    held = falses(state_length(L))
    for (nd, x) in enumerate(mesh.positions)
        held[position_index(L, nd, 2)] = x[2] == 0
    end
    @test count(_held_unknowns(def)) == 5
    @test _held_unknowns(def) == held

    # The entries of the two unknowns the cells and nodes share. By row: the area's,
    # which reads every cell's history pair and the area, and the lateral rate's, which
    # reads the pair, all that the pair's rates read, the area and itself. By column:
    # the area's, in the rows of every cell and node on a planar section, whose depth
    # it sets, and in the two dense rows alone on a meridian section; and the lateral
    # rate's, in the nodes' lateral positions, the multipliers' balances and the
    # deformation gradients, and in its own row.
    shared = [area_index(L), lateral_rate_index(L)]
    others = setdiff(1:state_length(L), shared)
    origin = topo isa MeridianTopology ? 0.0 : 0.01
    lateral = [position_index(L, nd, 1) for nd = 1:n_nodes(L)]

    hot = _hot_state_under_law(cp)
    @test hot[shared[1]] != topo.cross_section
    states = ["the start" => cp.u0, "a hot state" => hot]
    append!(states, _trial_states_under_law(cp))
    whole, rows, columns = 0.0, 0.0, 0.0
    for (state, u) in states
        @testset "$state" begin
            Jd = dense_jacobian(def, ws, u, 0.5)
            J = jac_prototype(cj)
            fill!(nonzeros(J), 1.0)
            jacobian!(J, cj, u, 0.5)
            free = without_held_columns(Jd, cp, u, 0.5; J)
            @test isempty(missing_entries(free, cj.pattern))
            passed, difference = _entry_differences(J, free)
            @test passed
            whole = max(whole, difference)
            passed, difference = _entry_differences(J[shared, :], free[shared, :])
            @test passed
            rows = max(rows, difference)
            # Each entry of a column against the column's largest.
            passed, difference =
                _entry_differences(transpose(J[:, shared]), transpose(free[:, shared]))
            @test passed
            columns = max(columns, difference)
            # A node's lateral velocity is `(x − x₀) θ_A/2`.
            stretch = (u[lateral] .- origin) ./ 2
            @test Jd[lateral, shared[2]] == stretch
            @test J[lateral, shared[2]] == stretch
            topo isa MeridianTopology && @test all(iszero, Jd[others, shared[1]])
        end
    end
    @info "$name under the law, $energy form, deformation $deformation: the colored Jacobian against the dense one" states =
        length(states) colors = cj.n_colors held = count(_held_unknowns(def)) area_ratio =
        hot[shared[1]] / topo.cross_section whole rows columns
end

# The sections, each with whether its cells carry the deformation gradient.
const _SECTIONS_UNDER_LAW = (
    ("a slab", _lattice_under_law(), false),
    ("a slab", _lattice_under_law(), true),
    ("a meridian section", _lattice_under_law(; coordinates = Cylindrical()), false),
    ("a meridian section", _lattice_under_law(; coordinates = Cylindrical()), true),
)

@testset "the colored Jacobian of a section under a lateral shrinkage law contains the dense one at physical and trial states: $(name), $(energy) form, deformation $(deformation)" for (
        name,
        mesh,
        deformation,
    ) in _SECTIONS_UNDER_LAW,
    energy in (:temperature, :enthalpy)

    _jacobian_under_law(name, mesh, energy, deformation)
end

# ============================================================================
# The pore-closure margin
# ============================================================================

# The cells' volumes at the node positions of `u`, were the cross-section area `A`.
function _volumes_at_area(cp, u, A)
    L, topo = cp.def.layout, cp.def.setup.topology
    x = [u[position_index(L, nd, k)] for nd = 1:n_nodes(L) for k = 1:dimension(L)]
    g = MeshGeometry{Float64}(topo)
    geometry!(g, x, lateral_measure(topo, A), topo)
    return g.cell_volume
end

# The volume of the skeleton of cell `i` at the state `u`: its condensed masses over
# their intrinsic densities at the cell's temperature `T`.
_skeleton_volume(cp, u, i, T) = sum(
    u[mass_index(cp.def.layout, i, j)] / get_intrinsic_density(component, T) for
    (j, component) in enumerate(cp.def.setup.material.components) if !is_gas(component)
)

# The margin of a cell is `δφ + |skeleton/V²| δV`, with `δV` linear in the area's
# absolute tolerance: with that tolerance at zero and at a whole area the two margins
# differ by `skeleton/V² · |∂V/∂A| · A`, a difference as large as the volume fraction
# of the skeleton, beside which the rest of the margin's round-off is nothing. The
# sensitivity is the central difference of the cell's volume over the areas
# `A (1 ± 1e-5)`. The volume goes at most as the area's square root, so the difference
# leaves out `(1e-5)²/8` of the sensitivity, 1e-11, and its round-off is that of a
# volume over 1e-5, under 1e-10: both below the bound of 1e-8.
function _area_term_of_the_margin(name, problem, energy)
    cp = setup(problem; use_ale = true, energy_state = energy)
    L, topo = cp.def.layout, cp.def.setup.topology
    u = _hot_state_under_law(cp)
    A = u[area_index(L)]
    @test A != topo.cross_section
    residual!(similar(u), u, cp.def, 0.5, cp.ws)
    ds, check = cp.ws.derived, DomainCheck(cp)
    function margins(δA)
        check.abstol[area_index(L)] = δA
        return [Integration._pore_margin(check, ds, i) for i = 1:n_cells(L)]
    end
    without, with = margins(0.0), margins(A)

    V = _volumes_at_area(cp, u, A)
    above, below = A * (1 + 1e-5), A * (1 - 1e-5)
    slope =
        (_volumes_at_area(cp, u, above) .- _volumes_at_area(cp, u, below)) ./
        (above - below)
    fraction = [_skeleton_volume(cp, u, i, ds.T[i]) / V[i] for i = 1:n_cells(L)]
    if topo isa MeridianTopology
        # The measure is the wedge angle: the area enters no volume.
        @test all(iszero, slope)
        @test with == without
        @info "$name, $energy form: the margin's term for the area" largest =
            maximum(with .- without)
        return
    end
    term = with .- without
    expected = fraction ./ V .* abs.(slope) .* A
    @test all(>(0), expected)
    @test all(abs.(term .- expected) .<= 1e-8 .* expected)
    # Against the term of a volume that goes as the area, `|V/A| δA`.
    @info "$name, $energy form: the margin's term for the area" area_ratio =
        A / topo.cross_section difference = maximum(abs.(term .- expected) ./ expected) share =
        extrema(term ./ fraction)
end

const _MARGINS_UNDER_LAW = (
    ("a slab", () -> lateral_section(_lattice_under_law())),
    (
        "a slab of depth 0.05",
        () -> lateral_section(_lattice_under_law(; cross_section = 0.05)),
    ),
    ("a line", () -> lateral_line(lateral_heights(8))),
    (
        "a meridian section",
        () -> lateral_section(_lattice_under_law(; coordinates = Cylindrical())),
    ),
)

@testset "the pore-closure margin's term for the area is the cell volume's own sensitivity to the area: $(name), $(energy) form" for (
        name,
        build,
    ) in _MARGINS_UNDER_LAW,
    energy in (:temperature, :enthalpy)

    _area_term_of_the_margin(name, build(), energy)
end
