using Test
using LinearAlgebra
using Random
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: MeshGeometry
using Pyrolysis.States
using Pyrolysis.States: StateLayout, state_length
using Pyrolysis.Kernels: Contributions
using Pyrolysis.Closures
using Pyrolysis.Closures:
    PotentialClosure,
    WeightedPotentialClosure,
    NodeDirections,
    consistent_multipliers,
    multiplier_rows!
using Pyrolysis.Integration: setup

# Under the column closure every node keeps to the direction of its column. The
# cells' balances then fix the motion of a level of cells up to one freedom, which
# the least norm chooses. The tests hold the velocities to the exact uniform strain
# and to the closed form of a level.

const _HEIGHT = 0.01
const _WIDTH = 0.02

# The `n + 1` nodes of an interval of length `ℓ`, evenly spaced at `power = 1`.
_nodes(n, ℓ; power = 1) = ℓ .* (collect(0:n) ./ n) .^ power

_inert() = Material(
    name = :solid,
    components = (SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0),),
    reactions = (),
)

# The setup of an inert solid on the moving `mesh`, heated on its free side.
function _setup(mesh; options...)
    side =
        first(t for t in (:top, :outer, :right) if t in keys(mesh.topology.boundary_tags))
    problem = PyrolysisProblem(
        mesh = mesh,
        material = _inert(),
        bc_set = BoundaryConditionSet(thermal = NamedTuple{(side,)}((HeatFluxBC(1e4),))),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    return setup(problem; use_ale = true, options...)
end
_closure(mesh; closure = :column, options...) =
    _setup(mesh; closure, options...).def.closure

# The derived state of an inert solid on `mesh` with its nodes at `x`, the
# coordinates of every node in turn, and empty contributions.
function _state(mesh; x = reduce(vcat, mesh.positions))
    material = _inert()
    topo = mesh.topology
    D = length(first(mesh.positions))
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, mesh.positions), topo.cross_section, topo)
    n = n_cells(topo)
    masses = reshape(1000.0 .* g.cell_volume, 1, n)
    reference = CellReference(mesh, masses, material; reltol = 1e-6, threshold = 1e-2)
    state_setup = StateSetup(topo, material, reference, nothing)
    layout =
        StateLayout(1, topo, TemperatureState(); moving = true, unknowns = :multipliers)
    ds = DerivedState{Float64}(layout, state_setup, fill(300.0, n))
    u = zeros(state_length(layout))
    for i = 1:n
        u[mass_index(layout, i, 1)] = masses[1, i]
        u[energy_index(layout, i)] = 300.0
    end
    for nd = 1:n_nodes(topo), k = 1:D
        u[position_index(layout, nd, k)] = x[D*(nd-1)+k]
    end
    derive!(ds, u, layout, state_setup)
    c = Contributions{Float64}(1, 0, n, n_faces(topo), n_nodes(topo), D)
    return (; ds, c, state_setup, topo, D, n)
end

# The closure's node velocities (D × nodes) and the balances' residuals at the
# multipliers `φ` and the strain rates `θ`; `unmet` is the largest residual over the
# largest `|θV|`.
function _at_multipliers(s, cl, φ, θ)
    s.c.θ .= θ
    s.ds.multiplier .= φ
    correction!(s.ds, cl, s.state_setup)
    multiplier_rows!(s.c, cl, s.ds, s.topo)
    rows = copy(s.c.r_multiplier)
    unmet = maximum(abs, rows) / maximum(abs, θ .* s.ds.V_eval)
    return (; w = reshape(copy(s.ds.w), s.D, :), φ = copy(φ), rows, unmet)
end

# The same at the multipliers that satisfy the balances.
function _consistent(s, cl, θ)
    s.c.θ .= θ
    return _at_multipliers(s, cl, consistent_multipliers(cl, s.c, s.ds, s.topo), θ)
end

# The cells of `mesh` with the columns declared as `columns`, its nodes at
# `positions` and the sides of its cells tagged as they are.
function _declared(mesh, columns; positions = mesh.positions, pinned = (:bottom,))
    topo = mesh.topology
    return cell_mesh(
        positions,
        [c.nodes for c in topo.cells];
        tag = (i, k, side) -> topo.faces[topo.cells[i].faces[2k-1+side]].tag,
        coordinates = topo isa MeshTopology{2,Cylindrical} ? Cylindrical() : Planar(),
        pinned,
        columns,
    )
end

# ============================================================================
# Uniform strain
# ============================================================================

_upward(p::SVector{D}) where {D} = SVector{D,Float64}(ntuple(k -> k == D, D))
_outward(p) = SVector(1.0, 0.0)
_radially(p) = p / norm(p)

# The velocity over θ of a node at the distance `r` from an axis, its column held at
# the radius `r0`: the volume between grows at the rate θ.
_radial_rise(r, r0) = (r^2 - r0^2) / 2r

# Meshes whose rows of nodes are level: the columns' direction and the exact velocity
# over θ along it, at a node's position.
function _level_meshes()
    rz = Cylindrical()
    x, z = _nodes(4, _WIDTH), _nodes(8, _HEIGHT)
    xs, zs = _nodes(5, _WIDTH; power = 1.7), _nodes(8, _HEIGHT; power = 1.6)
    r, h = _nodes(8, _HEIGHT), _nodes(4, _HEIGHT)
    rs, hs = _nodes(8, _HEIGHT; power = 1.6), _nodes(5, _HEIGHT; power = 1.7)
    rays, uneven = _nodes(5, π / 3), _nodes(5, π / 3; power = 1.7)
    sector(angles) = sector_mesh(0.01 .+ r, angles; pinned = (:inner,))
    rise = last
    from_axis(p) = _radial_rise(p[1], 0.0)
    ring(p) = _radial_rise(norm(p), 0.01)
    return (
        ("a slab", box_mesh(x, z), _upward, rise),
        ("a stretched slab", box_mesh(xs, zs), _upward, rise),
        ("a section with axial columns", box_mesh(x, z; coordinates = rz), _upward, rise),
        (
            "a stretched section with axial columns",
            box_mesh(xs, zs; coordinates = rz),
            _upward,
            rise,
        ),
        (
            "a hollow section with axial columns",
            box_mesh(0.004 .+ x, z; coordinates = rz),
            _upward,
            rise,
        ),
        (
            "a section with radial columns",
            box_mesh(r, h; coordinates = rz, columns = 1),
            _outward,
            p -> p[1] / 2,
        ),
        (
            "a stretched section with radial columns",
            box_mesh(rs, hs; coordinates = rz, columns = 1),
            _outward,
            p -> p[1] / 2,
        ),
        (
            "a hollow section with radial columns",
            box_mesh(0.004 .+ r, h; coordinates = rz, columns = 1),
            _outward,
            p -> _radial_rise(p[1], 0.004),
        ),
        ("a sector", sector(rays), _radially, ring),
        ("a sector of unequal angles", sector(uneven), _radially, ring),
        (
            "hexahedra",
            box_mesh(_nodes(2, _WIDTH), _nodes(2, _WIDTH), _nodes(3, _HEIGHT)),
            _upward,
            rise,
        ),
        (
            "stretched hexahedra",
            box_mesh(
                _nodes(3, _WIDTH; power = 1.7),
                _nodes(2, _WIDTH; power = 1.3),
                _nodes(4, _HEIGHT; power = 1.6),
            ),
            _upward,
            rise,
        ),
    )
end

# The largest departure of the velocities `w` from `θ` times `rise` along the
# columns, and their largest part across them, over `θ` times the columns' height.
function _departures(w, θ, positions, direction, rise)
    along = across = 0.0
    for (n, p) in enumerate(positions)
        v = SVector{length(p)}(w[:, n])
        d = direction(p)
        along = max(along, abs(dot(v, d) - θ * rise(p)))
        across = max(across, norm(v - dot(v, d) * d))
    end
    return (along, across) ./ (abs(θ) * _HEIGHT)
end

function _uniform_strain(name, mesh, direction, rise)
    θ = 0.7
    cl = _closure(mesh)
    s = _state(mesh)
    v = _consistent(s, cl, fill(θ, s.n))
    along, across = _departures(v.w, θ, mesh.positions, direction, rise)
    @info "uniform strain on level rows: $name" along across unmet = v.unmet
    @test along <= 1e-12
    # A velocity held by component is zero across a column; a projected one is to
    # the projector's round-off.
    @test cl.free isa BitVector ? across == 0 : across <= 1e-12
    @test v.unmet <= 1e-12
    @test rank_check(cl, s.topo, s.ds.geometry)
end

@testset "uniform strain moves every node along its column by θ times its distance from the held end: $name" for (
    name,
    mesh,
    direction,
    rise,
) in _level_meshes()
    _uniform_strain(name, mesh, direction, rise)
end

function _random_balances(mesh)
    cl = _closure(mesh)
    s = _state(mesh)
    rng = Xoshiro(7)
    for _ = 1:5
        @test _consistent(s, cl, 2 .* rand(rng, s.n) .- 1).unmet <= 1e-12
    end
end

@testset "at random strain rates the velocities meet every cell's balance: $name" for (
    name,
    mesh,
) in _level_meshes()
    _random_balances(mesh)
end

# The largest departure from the uniform strain over θH on `M × M/2` cells whose
# columns, `shape` times as high as the first level mesh's by their relative place
# across it, are unequal.
function _tilted_departure(shape, coordinates, M)
    N = M ÷ 2
    q, h = _nodes(M, _WIDTH), _nodes(N, _HEIGHT)
    mesh = box_mesh(q, h; coordinates)
    x = reduce(
        vcat,
        [SVector(q[j], h[k] * shape((j - 1) / M)) for k = 1:(N+1) for j = 1:(M+1)],
    )
    cl = _closure(mesh)
    @test (cl isa WeightedPotentialClosure) == (coordinates isa Cylindrical)
    s = _state(mesh; x)
    w = _consistent(s, cl, ones(s.n)).w
    # The exact motion satisfies the balances: the departure is the least norm's.
    s.ds.w .= [iseven(i) ? x[i] : 0.0 for i in eachindex(x)]
    multiplier_rows!(s.c, cl, s.ds, s.topo)
    @test maximum(abs, s.c.r_multiplier) <= 1e-12 * maximum(s.ds.V_eval)
    return maximum(abs(w[2, n] - x[2n]) for n in axes(w, 2)) / _HEIGHT
end

function _tilted_rows(name, shape, coordinates)
    cells = (4, 8, 16, 32)
    departures = [_tilted_departure(shape, coordinates, M) for M in cells]
    orders = log2.(departures[1:(end-1)] ./ departures[2:end])
    @info "uniform strain on tilted rows: $name" cells departures = Tuple(departures) orders =
        Tuple(orders)
    @test all(>=(0.9), orders)
end

_wedge(s) = 1 - 0.25s
_jump(s) = s < 0.5 ? 0.75 : 1.0

# On tilted rows the least norm adds to the uniform strain a part that alternates
# from column to column and falls with the width of the cells.
@testset "on tilted rows the departure from the uniform strain falls at every doubling of the mesh: $name" for (
    name,
    shape,
    coordinates,
) in (
    ("a slab, its top a wedge", _wedge, Planar()),
    ("a slab, its top with a jump", _jump, Planar()),
    ("a section from the axis, its top a wedge", _wedge, Cylindrical()),
    ("a section from the axis, its top with a jump", _jump, Cylindrical()),
)
    _tilted_rows(name, shape, coordinates)
end

# ============================================================================
# The least norm on a level of cells
# ============================================================================

# Two-point Gauss points on (0, 1): exact to degree three in each coordinate, which
# covers the lumped volumes.
const _GAUSS = ((1 - 1 / sqrt(big(3))) / 2, (1 + 1 / sqrt(big(3))) / 2)

# The cell between the columns at `qa` and `qb` (their coordinates across, or their
# angles on a sector), from the heights `a0` to `a1` on the first and `b0` to `b1` on
# the second (radii on a sector): its lumped volumes by column and level, and the
# sweep weights of its upper face at each column for motions along them.
function _cell_metrics(kind, (qa, qb), (a0, a1), (b0, b1))
    lumped = zeros(BigFloat, 2, 2)
    for ξ in _GAUSS, η in _GAUSS     # ξ along the columns, η across them
        if kind === :sector
            ra, rb = a0 + ξ * (a1 - a0), b0 + ξ * (b1 - b0)
            J = ((1 - η) * (a1 - a0) * rb + η * (b1 - b0) * ra) * sin(qb - qa)
        else
            measure = kind === :section ? 2 * big(π) * (qa + η * (qb - qa)) : big(1)
            J = measure * (qb - qa) * ((1 - η) * (a1 - a0) + η * (b1 - b0))
        end
        lumped .+= [1 - η, η] .* [1 - ξ ξ] .* (J / 4)
    end
    L = qb - qa
    sweeps =
        kind === :sector ? (b1 * sin(L) / 2, a1 * sin(L) / 2) :
        kind === :section ? 2 * big(π) .* (L * (qa / 3 + qb / 6), L * (qa / 6 + qb / 3)) :
        (L / 2, L / 2)
    return lumped, sweeps
end

# The velocities along the columns (column × row of nodes) of least norm
# `Σ_n Ω_n w_n²` that satisfy the balances at the strain rates `θ` (column × level),
# `Ω` the lumped volumes with each cell's times its weight `ψ`. The balances of a
# column's cells up to a level add up to
#
#     s_j w_j + s′_j w_{j+1} = Σ_{l ≤ k} θ_{jl} V_{jl},
#
# one equation per column for the row of nodes above the level, so its velocities are
# `p + a m`: `p` a solution, `m` that of the homogeneous equations, and `a` from the
# stationarity `Σ_j Ω_j m_j w_j = 0`.
function _least_norm(kind, q, heights, θ, ψ)
    M, N = size(θ)
    q, h = big.(q), big.(heights)
    Ω = zeros(BigFloat, M + 1, N + 1)
    sweeps = Matrix{NTuple{2,BigFloat}}(undef, M, N)
    volume = zeros(BigFloat, M, N)
    for k = 1:N, j = 1:M
        lumped, sweeps[j, k] = _cell_metrics(
            kind,
            (q[j], q[j+1]),
            (h[j, k], h[j, k+1]),
            (h[j+1, k], h[j+1, k+1]),
        )
        volume[j, k] = sum(lumped)
        Ω[j:(j+1), k:(k+1)] .+= ψ[j] .* lumped
    end
    w = zeros(BigFloat, M + 1, N + 1)
    swept = zeros(BigFloat, M)
    for k = 1:N
        p, m = zeros(BigFloat, M + 1), ones(BigFloat, M + 1)
        for j = 1:M
            swept[j] += θ[j, k] * volume[j, k]
            s, s′ = sweeps[j, k]
            p[j+1] = (swept[j] - s * p[j]) / s′
            m[j+1] = -m[j] * s / s′
        end
        Ωk = Ω[:, k+1]
        a = -sum(Ωk .* m .* p) / sum(Ωk .* m .^ 2)
        w[:, k+1] = p .+ a .* m
    end
    return w
end

# The weight of each column's cells: on a section with axial columns the inverse
# square of the cells' mean radius over the outer radius, one elsewhere.
_column_weights(kind, q) =
    kind === :section ?
    [(2 * big(q[end]) / (big(q[j]) + q[j+1]))^2 for j = 1:(length(q)-1)] :
    ones(BigFloat, length(q) - 1)

# Every column's heights of the rows of nodes `z`, each cell of it shorter by a
# random fraction up to 30 %.
function _shrunk(rng, columns, z)
    heights = fill(z[1], columns, length(z))
    for j = 1:columns, k = 2:length(z)
        heights[j, k] = heights[j, k-1] + (z[k] - z[k-1]) * (1 - 0.3rand(rng))
    end
    return heights
end

function _against_the_least_norm(kind, M)
    N = 4
    rng = Xoshiro(100M + 7)
    θ = 2 .* rand(rng, M, N) .- 1
    if kind === :sector
        q = _nodes(M, π / 3) .+ [0; 0.02 .* (rand(rng, M - 1) .- 0.5); 0]
        radii = 0.01 .+ _nodes(N, _HEIGHT)
        mesh = sector_mesh(radii, q; pinned = (:inner,))
        heights = _shrunk(rng, M + 1, radii)
        node = (j, k) -> k + (j - 1) * (N + 1)
        cell = (j, k) -> k + (j - 1) * N
        direction = j -> SVector(cos(q[j]), sin(q[j]))
        place = (j, k) -> heights[j, k] * direction(j)
        metric = :sector
    else
        inner = kind === :hollow ? 0.004 : 0.0
        q = inner .+ [0; cumsum(_WIDTH / M .* (1 .+ 0.4 .* (rand(rng, M) .- 0.5)))]
        coordinates = kind === :slab ? Planar() : Cylindrical()
        mesh = box_mesh(q, _nodes(N, _HEIGHT); coordinates)
        heights = _shrunk(rng, M + 1, _nodes(N, _HEIGHT))
        node = (j, k) -> j + (k - 1) * (M + 1)
        cell = (j, k) -> j + (k - 1) * M
        direction = j -> SVector(0.0, 1.0)
        place = (j, k) -> SVector(q[j], heights[j, k])
        metric = kind === :slab ? :slab : :section
    end
    x = zeros(2 * (M + 1) * (N + 1))
    for j = 1:(M+1), k = 1:(N+1)
        n = node(j, k)
        x[(2n-1):2n] = place(j, k)
    end
    rates = zeros(M * N)
    for j = 1:M, k = 1:N
        rates[cell(j, k)] = θ[j, k]
    end
    cl = _closure(mesh)
    @test cl.free isa (kind === :sector ? NodeDirections : BitVector)
    @test (cl isa WeightedPotentialClosure) == (metric === :section)
    v = _consistent(_state(mesh; x), cl, rates)
    exact = _least_norm(metric, q, heights, θ, _column_weights(metric, q))
    along = [dot(v.w[:, node(j, k)], direction(j)) for j = 1:(M+1), k = 1:(N+1)]
    difference = Float64(maximum(abs, along .- exact) / maximum(abs, exact))
    @info "the least norm on $kind, $M x $N cells" difference unmet = v.unmet
    @test difference <= 1e-12
    @test v.unmet <= 1e-12
end

@testset "on a level the least norm chooses the closed form of the telescoped balances: $kind, $M columns" for kind in
                                                                                                               (
        :slab,
        :section,
        :hollow,
        :sector,
    ),
    M in (7, 8)

    _against_the_least_norm(kind, M)
end

# One level of cells under a section's inner half shrinking at the rate one: the
# velocities of its top over the recession of the shrinking cells, from the closure
# and from the closed form at the cells' weights `ψ`.
function _inner_half(cl, mesh, q, ψ)
    M = length(q) - 1
    θ = [j <= M ÷ 2 ? -1.0 : 0.0 for j = 1:M]
    w = _consistent(_state(mesh), cl, θ).w[2, (M+2):end] ./ _HEIGHT
    heights = [zeros(M + 1) fill(_HEIGHT, M + 1)]
    exact = _least_norm(:section, q, heights, reshape(θ, M, 1), ψ)[:, 2] ./ _HEIGHT
    return w, exact
end

function _axis_node(M, weighted, unweighted)
    q = _nodes(M, _WIDTH)
    box(; options...) = box_mesh(q, [0.0, _HEIGHT]; coordinates = Cylindrical(), options...)
    mesh = box()
    cl = _closure(mesh)
    alike = PotentialClosure(mesh.topology; slip = (:axis => 1,), columns = true)
    for (closure, ψ, axis, name) in (
        (cl, _column_weights(:section, q), weighted, "weighted"),
        (alike, ones(BigFloat, M), unweighted, "every cell alike"),
    )
        w, exact = _inner_half(closure, mesh, q, ψ)
        scale = maximum(abs, exact)
        difference = Float64(maximum(abs, w .- exact) / scale)
        @info "the axis node, $M rings, $name" axis = w[1] neighbour = w[2] difference
        @test abs(w[1] - exact[1]) <= 1e-12 * scale
        @test abs(w[2] - exact[2]) <= 1e-12 * scale
        # The closed form's value, to three decimals.
        @test abs(exact[1] - axis) <= 5e-4
    end
    walls = (:bottom => 2, :top => 2)
    free = _closure(box(; pinned = ()); closure = :potential, slip = walls)
    @test free isa PotentialClosure
    @test free.cell_weight === nothing
end

@testset "the weight at the axis: on one level of a section with axial columns the axis node follows the hot inner half: $M rings" for (
    M,
    weighted,
    unweighted,
) in (
    (20, -0.901, 1.552),
    (40, -0.923, 2.229),
    (80, -0.939, 3.076),
)
    _axis_node(M, weighted, unweighted)
end

# ============================================================================
# The cells' weights
# ============================================================================

function _weights()
    rz = Cylindrical()
    q, z = [0.0, 0.003, 0.007, 0.012, 0.02], [0.0, 0.002, 0.005, 0.01]
    # Axial columns: from the axis, and hollow.
    for r in (q, 0.004 .+ q)
        mesh = box_mesh(r, z; coordinates = rz)
        cl = _closure(mesh)
        x = mesh.positions
        mean_radius = [sum(n -> x[n][1], c.nodes) / 4 for c in mesh.topology.cells]
        @test cl isa WeightedPotentialClosure
        @test cl.cell_weight == (maximum(first, x) ./ mean_radius) .^ 2
        @test _closure(mesh; closure = :potential).cell_weight === nothing
    end
    # Hollow, its columns leaning by 10° off the radius.
    lean = SVector(cosd(10), sind(10))
    box = box_mesh(0.004 .+ q, z; coordinates = rz)
    positions = [SVector(p[1], p[2] + (p[1] - 0.004) * tand(10)) for p in box.positions]
    leaning = _declared(box, fill(lean, length(positions)); positions, pinned = (:left,))
    for mesh in (
        box_mesh(q, z),
        box_mesh(q, z; coordinates = rz, columns = 1),
        sector_mesh(0.01 .+ z, _nodes(4, π / 3); pinned = (:inner,)),
        box_mesh([0.0, 0.01], q, z),
        leaning,
    )
        cl = _closure(mesh)
        @test cl.cell_weight === nothing
        @test !(cl isa WeightedPotentialClosure)
    end
end

@testset "a cell of a meridian section counts in the column closure's norm by the inverse square of its mean radius over the outer radius" begin
    _weights()
end

function _columns_by_node()
    q, z = [0.0, 0.003, 0.007, 0.012, 0.02], [0.0, 0.002, 0.005, 0.01]
    box = box_mesh(q, z; coordinates = Cylindrical())
    mesh = _declared(box, fill(SVector(0.0, 1.0), length(box.positions)))
    cl = _closure(mesh)
    @test cl.cell_weight === nothing
    alike = PotentialClosure(
        mesh.topology;
        slip = (:axis => 1,),
        columns = true,
        cell_weight = nothing,
    )
    s = _state(mesh)
    θ = 2 .* rand(Xoshiro(3), s.n) .- 1
    v, v′ = _consistent(s, cl, θ), _consistent(s, alike, θ)
    @test v.φ == v′.φ
    @test v.w == v′.w
    @test v.rows == v′.rows
    # The declared axis weighs the cells, and moves the nodes otherwise.
    weighted = _consistent(_state(box), _closure(box), θ)
    @test maximum(abs, weighted.w .- v.w) > 1e-3 * maximum(abs, v.w)
end

@testset "a section whose columns are given node by node counts every cell alike" begin
    _columns_by_node()
end

@testset "the column closure refuses a section that declares no columns" begin
    box = box_mesh(_nodes(4, _WIDTH), _nodes(3, _HEIGHT); coordinates = Cylindrical())
    @test_throws ArgumentError(
        "the column closure needs a mesh that declares its columns (`columns` of its " *
        "generator)",
    ) _setup(_declared(box, nothing); closure = :column)
end

# ============================================================================
# The acceptance of the consistent multipliers
# ============================================================================

# What the multipliers `φ` leave of the balances `D w = b`, `w = W⁻¹ Dᵀ (ψ φ)`: its
# norm, that of `b`, and that of the balances' own terms `|D| |w|`.
function _unmet_balances(s, cl, φ, θ)
    Dop, W, _ = Pyrolysis.Closures._operator(cl, s.topo, s.ds.geometry, s.ds.active)
    b = θ .* s.ds.V_eval
    w = (Dop' * (cl.cell_weight === nothing ? φ : cl.cell_weight .* φ)) ./ W
    return norm(Dop * w - b), norm(b), norm(abs.(Dop) * abs.(w))
end

# One hot column on 100 × 50 cells: it moves every column of its level, so the
# balances' terms are far larger than the hot column's own volume change.
function _accepted(coordinates, hot)
    M, N = 100, 50
    mesh = box_mesh(_nodes(M, _WIDTH), _nodes(N, _HEIGHT); coordinates)
    cl = _closure(mesh)
    s = _state(mesh)
    θ = [mod1(i, M) == hot ? -1.0 : 0.0 for i = 1:s.n]
    s.c.θ .= θ
    φ = consistent_multipliers(cl, s.c, s.ds, s.topo)
    unmet, change, terms = _unmet_balances(s, cl, φ, θ)
    @info "the consistent multipliers of one hot column" coordinates over_the_change =
        unmet / change over_the_terms = unmet / (change + terms)
    @test unmet <= 1e-10 * (change + terms)
    return unmet / change
end

const _UNDETERMINED =
    ArgumentError("the potential closure's balances do not determine the multipliers")

# A box with every side pinned cannot change its volume; `factors` says whether its
# singular system passes the Cholesky factorization on round-off pivots.
function _refused(nx, ny, factors)
    mesh = box_mesh(
        _nodes(nx, _WIDTH),
        _nodes(ny, _HEIGHT);
        pinned = (:bottom, :top, :left, :right),
    )
    s = _state(mesh)
    cl = PotentialClosure(s.topo)
    @test !rank_check(cl, s.topo, s.ds.geometry)
    Dop, W, _ = Pyrolysis.Closures._operator(cl, s.topo, s.ds.geometry, s.ds.active)
    A = Symmetric(Dop * Diagonal(1 ./ W) * Dop')
    @test issuccess(cholesky(A; check = false)) == factors
    for θ in (ones(s.n), randn(Xoshiro(1), s.n))
        s.c.θ .= θ
        @test_throws _UNDETERMINED consistent_multipliers(cl, s.c, s.ds, s.topo)
    end
end

@testset "the consistent multipliers are accepted by the balances at their velocities and refused where the system is singular" begin
    # On the section the volume change alone is too small a scale for the balances.
    @test _accepted(Cylindrical(), 1) > 1e-10
    _accepted(Planar(), 50)
    _refused(6, 4, true)
    _refused(2, 2, false)
end

# ============================================================================
# The two forms of the free subspaces
# ============================================================================

# A box of `M × N` cells whose columns have shrunk by their own fractions, its
# nodes' coordinates in turn, and random strain rates.
function _shrunk_box(rng, M, N, coordinates)
    q, z = _nodes(M, _WIDTH), _nodes(N, _HEIGHT)
    heights = _shrunk(rng, M + 1, z)
    x = reduce(vcat, [SVector(q[j], heights[j, k]) for k = 1:(N+1) for j = 1:(M+1)])
    return box_mesh(q, z; coordinates), x, randn(rng, M * N)
end

function _forms_along_the_axis(M, N, coordinates)
    box, x, θ = _shrunk_box(Xoshiro(20261221), M, N, coordinates)
    mesh = _declared(box, fill(SVector(0.0, 1.0), length(box.positions)))
    slip = coordinates isa Cylindrical ? (:axis => 1,) : ()
    flags = PotentialClosure(box.topology; slip, columns = true)
    directions = PotentialClosure(mesh.topology; slip, columns = true)
    @test flags.free isa BitVector
    @test directions.free isa NodeDirections
    s, s′ = _state(box; x), _state(mesh; x)
    v, v′ = _consistent(s, flags, θ), _consistent(s′, directions, θ)
    same = _at_multipliers(s′, directions, v.φ, θ)
    difference = maximum(abs, v′.w .- v.w) / maximum(abs, v.w)
    @info "directions along the axis, $M x $N cells" coordinates difference
    @test same.w == v.w
    @test difference <= 1e-12
end

function _forms_turned(M, N, degrees)
    box, x, θ = _shrunk_box(Xoshiro(11), M, N, Planar())
    R = @SMatrix [cosd(degrees) -sind(degrees); sind(degrees) cosd(degrees)]
    turned = _declared(
        box,
        fill(R * SVector(0.0, 1.0), length(box.positions));
        positions = [R * p for p in box.positions],
    )
    x′ = reduce(vcat, [R * SVector(x[2n-1], x[2n]) for n in eachindex(box.positions)])
    flags, directions = _closure(box), _closure(turned)
    @test flags.free isa BitVector
    @test directions.free isa NodeDirections
    s′ = _state(turned; x = x′)
    v, v′ = _consistent(_state(box; x), flags, θ), _consistent(s′, directions, θ)
    same = _at_multipliers(s′, directions, v.φ, θ)
    scale = maximum(abs, v.w)
    difference = maximum(abs, R' * v′.w .- v.w) / scale
    @info "the slab turned by $degrees degrees, $M x $N cells" difference
    @test difference <= 1e-12
    @test maximum(abs, R' * same.w .- v.w) <= 1e-12 * scale
end

@testset "the directions form gives the flags form's velocities" begin
    for (M, N) in ((8, 8), (20, 10))
        for coordinates in (Planar(), Cylindrical())
            _forms_along_the_axis(M, N, coordinates)
        end
        for degrees in (30, 73)
            _forms_turned(M, N, degrees)
        end
    end
end

# ============================================================================
# A closed ring
# ============================================================================

# The annulus of 4 × `rays` cells whose rays are its columns, held at its inner
# circle.
function _ring(rays)
    annulus = annulus_mesh(0.01 .+ _nodes(4, _HEIGHT), rays)
    return _declared(annulus, annulus.positions; pinned = (:inner,))
end

# Going round the ring, the motion that leaves every balance of a level at zero
# changes its sign from ray to ray: it closes on itself where the rays are even in
# number, and the balances then do not determine the motion.
@testset "the rank check refuses a closed ring of an even number of rays under the column closure" begin
    for rays in (24, 8)
        @test_throws ArgumentError("the closure's rows do not determine the mesh's motion") _setup(
            _ring(rays);
            closure = :column,
        )
    end
    for rays in (23, 7)
        mesh = _ring(rays)
        s = _state(mesh)
        θ = 0.7
        v = _consistent(s, _closure(mesh), fill(θ, s.n))
        along, across =
            _departures(v.w, θ, mesh.positions, _radially, p -> _radial_rise(norm(p), 0.01))
        @info "uniform strain on a ring of $rays rays" along across
        @test along <= 1e-12
        @test across <= 1e-12
        @test v.unmet <= 1e-12
    end
end
