using Test
using LinearAlgebra
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: MeshGeometry
using Pyrolysis.States
using Pyrolysis.States: StateLayout, state_length
using Pyrolysis.Kernels: Contributions
using Pyrolysis.Closures
using Pyrolysis.Closures: PotentialClosure, consistent_multipliers, multiplier_rows!

# A single inert solid on a moving `mesh`: its derived state at the mesh's
# positions and empty contributions, the closure's unknowns `unknowns`.
function _state(mesh; unknowns = :velocities)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0)
    material = Material(name = :solid, components = (s,), reactions = ())
    topo = mesh.topology
    D = length(first(mesh.positions))
    x = reduce(vcat, mesh.positions)
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, x, topo.cross_section, topo)
    n = n_cells(topo)
    m0 = reshape(1000.0 .* g0.cell_volume, 1, n)
    reference = CellReference(mesh, m0, material; reltol = 1e-6, threshold = 1e-2)
    setup = StateSetup(topo, material, reference, nothing)
    layout = StateLayout(1, topo, TemperatureState(); moving = true, unknowns)
    ds = DerivedState{Float64}(layout, setup, fill(300.0, n))
    u = zeros(state_length(layout))
    for i = 1:n
        u[mass_index(layout, i, 1)] = m0[1, i]
        u[energy_index(layout, i)] = 300.0
    end
    for nd = 1:n_nodes(topo), k = 1:D
        u[position_index(layout, nd, k)] = x[D*(nd-1)+k]
    end
    derive!(ds, u, layout, setup)
    c = Contributions{Float64}(1, 0, n, n_faces(topo), n_nodes(topo), D)
    return (; ds, c, setup, topo, D, n)
end

# The potential closure's velocities and balance residuals at strain rates θ.
function _potential(mesh, θ; slip = ())
    s = _state(mesh; unknowns = :multipliers)
    cl = PotentialClosure(s.topo; slip)
    s.c.θ .= θ
    s.ds.multiplier .= consistent_multipliers(cl, s.c, s.ds, s.topo)
    correction!(s.ds, cl, s.setup)
    multiplier_rows!(s.c, cl, s.ds, s.topo)
    return (; s..., cl, w = reshape(copy(s.ds.w), s.D, :))
end

@testset "two unit squares: the lumped weights keep a uniform expansion uniform" begin
    mesh = box_mesh(0:1.0:2.0, 0:1.0)
    # Bottom pinned, lateral motion suppressed: only the top nodes rise.
    slip = (:left => 1, :right => 1, :top => 1)
    r = _potential(mesh, 1.0; slip)
    @test r.w[2, 4:6] ≈ [1.0, 1.0, 1.0] atol = 1e-12
    @test norm(r.w[1, :]) == 0
    @test norm(r.w[:, 1:3]) == 0
    @test maximum(abs, r.c.r_multiplier) < 1e-14
end

# Bottom pinned, the side walls slipping, the top free: the potential flow of
# a uniform expansion is the axial `θ z`.
@testset "uniform motion on a $(D)D block between slip walls" for (D, mesh, slip) in (
    (2, box_mesh(0:0.25:1.0, 0:0.2:0.6), [:left => 1, :right => 1]),
    (
        3,
        box_mesh(0:0.5:1.0, 0:0.5:1.0, 0:0.5:1.0),
        [:left => 1, :right => 1, :front => 2, :back => 2],
    ),
)
    θ = 0.7
    r = _potential(mesh, θ; slip)
    z = [p[D] for p in mesh.positions]
    @test r.w[D, :] ≈ θ .* z atol = 1e-12
    @test norm(r.w[1:(D-1), :]) < 1e-12
    @test maximum(abs, r.c.r_multiplier) < 1e-13
    @test rank_check(r.cl, r.topo, r.ds.geometry)
end

@testset "the rank check: a fully pinned body cannot expand" begin
    mesh = box_mesh(0:0.5:1.0, 0:0.5:1.0; pinned = (:bottom, :top, :left, :right))
    s = _state(mesh; unknowns = :multipliers)
    cl = PotentialClosure(s.topo)
    @test !rank_check(cl, s.topo, s.ds.geometry)
    s.c.θ .= 1.0
    @test_throws ArgumentError consistent_multipliers(cl, s.c, s.ds, s.topo)
    open = box_mesh(0:0.5:1.0, 0:0.5:1.0)
    so = _state(open; unknowns = :multipliers)
    @test rank_check(PotentialClosure(so.topo), so.topo, so.ds.geometry)
    @test_throws ArgumentError PotentialClosure(so.topo; slip = (:left => 3,))
    @test_throws ArgumentError PotentialClosure(
        box_mesh(0:1.0, 0:1.0; fixed = true).topology,
    )
end

# A 2 cm × 1 cm box of `nx × ny` cells and its metrics.
_box(nx, ny; options...) = box_mesh(
    range(0.0, 0.02; length = nx + 1),
    range(0.0, 0.01; length = ny + 1);
    options...,
)

function _metrics(mesh)
    topo = mesh.topology
    g = MeshGeometry{Float64}(topo)
    geometry!(g, reduce(vcat, mesh.positions), topo.cross_section, topo)
    return g
end

# The rows × columns of the sweep operator: a body whose operator has at least
# as many columns as rows is refused on the rank of its values, not its shape.
_shape(cl, topo, g) =
    size(first(Pyrolysis.Closures._operator(cl, topo, g, trues(n_cells(topo)))))

@testset "the rank check on operators deficient by their values" begin
    # Every side pinned: the interior nodes' components outnumber the cells,
    # and the balances are still dependent.
    for (nx, ny, shape) in ((6, 4, (24, 30)), (20, 10, (200, 342)))
        mesh = _box(nx, ny; pinned = (:bottom, :top, :left, :right))
        cl = PotentialClosure(mesh.topology)
        g = _metrics(mesh)
        @test _shape(cl, mesh.topology, g) == shape
        @test !rank_check(cl, mesh.topology, g)
    end
    # Between slip walls with every component of one interior cell's nodes
    # held: that cell's balance has no free component on any of its faces.
    for (nx, ny, cell, shape) in ((6, 4, 15, (24, 40)), (20, 10, 110, (200, 392)))
        mesh = _box(nx, ny)
        topo = mesh.topology
        cl = PotentialClosure(topo; slip = (:left => 1, :right => 1))
        g = _metrics(mesh)
        @test rank_check(cl, topo, g)
        for nd in topo.cells[cell].nodes, k = 1:2
            cl.free[2*(nd-1)+k] = false
        end
        @test _shape(cl, topo, g) == shape
        @test !rank_check(cl, topo, g)
    end
    # Two unit squares joined at one node: free, they are determined; with only
    # the joint free, its motion grows one square as it shrinks the other.
    positions = [
        SVector(0.0, 0.0),
        SVector(1.0, 0.0),
        SVector(1.0, 1.0),
        SVector(0.0, 1.0),
        SVector(2.0, 1.0),
        SVector(2.0, 2.0),
        SVector(1.0, 2.0),
    ]
    joined = cell_mesh(positions, [(1, 2, 4, 3), (3, 5, 7, 6)]; tag = (i, k, side) -> :wall)
    topo = joined.topology
    cl = PotentialClosure(topo)
    g = _metrics(joined)
    @test _shape(cl, topo, g) == (2, 14)
    @test rank_check(cl, topo, g)
    joint = only(intersect(topo.cells[1].nodes, topo.cells[2].nodes))
    for nd = 1:n_nodes(topo), k = 1:2
        nd == joint || (cl.free[2*(nd-1)+k] = false)
    end
    @test _shape(cl, topo, g) == (2, 2)
    @test !rank_check(cl, topo, g)
    # A box of 1250 cells between slip walls is determined.
    mesh = _box(50, 25)
    cl = PotentialClosure(mesh.topology; slip = (:left => 1, :right => 1))
    g = _metrics(mesh)
    @test _shape(cl, mesh.topology, g) == (1250, 2500)
    @test rank_check(cl, mesh.topology, g)
end

@testset "setup refuses a moving body its closure does not determine" begin
    solid = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0)
    problem = PyrolysisProblem(
        mesh = _box(6, 4; pinned = (:bottom, :top, :left, :right)),
        material = Material(name = :solid, components = (solid,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = HeatFluxBC(1e4),
                bottom = AdiabaticBC(),
                left = AdiabaticBC(),
                right = AdiabaticBC(),
            ),
        ),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    @test_throws ArgumentError("the closure's rows do not determine the mesh's motion") setup(
        problem;
        use_ale = true,
    )
    @test setup(problem) isa PreparedProblem
end

# CHOLMOD's supernodal factorization reaches the process's BLAS from about 5,000
# cells, and its solve on the box of three dimensions: at four threads both would
# run on several, and the multipliers' last bits would follow the count.
@testset "the consistent multipliers repeat their bits at any BLAS thread count: $(length(cells))D" for cells in
                                                                                                        (
    (100, 50),
    (30, 30, 30),
)
    widths = length(cells) == 2 ? (0.05, 0.012) : (0.05, 0.05, 0.012)
    mesh = box_mesh((range(0.0, w; length = n + 1) for (n, w) in zip(cells, widths))...)
    walls = length(cells) == 3 ? (:front => 2, :back => 2) : ()
    slip = (:left => 1, :right => 1, walls...)
    s = _state(mesh; unknowns = :multipliers)
    cl = PotentialClosure(s.topo; slip)
    s.c.θ .= [1.0 + 0.3 * sin(0.37 * i) for i = 1:s.n]
    found = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        φ1 = consistent_multipliers(cl, s.c, s.ds, s.topo)
        BLAS.set_num_threads(4)
        φ4 = consistent_multipliers(cl, s.c, s.ds, s.topo)
        @test BLAS.get_num_threads() == 4
        @test isequal(φ4, φ1)
    finally
        BLAS.set_num_threads(found)
    end
end

@testset "on a line the multipliers reproduce the balance rows: $(nameof(typeof(coords)))" for coords in
                                                                                               (
    Planar(),
    Cylindrical(),
    Spherical(),
)
    x = [0.1, 0.25, 0.45, 0.7, 1.0]
    mesh = line_mesh(x; coordinates = coords)
    θ = [0.3, -0.1, 0.5, 0.2]
    r = _potential(mesh, θ)
    s = _state(mesh)
    cl = BalanceRowClosure(s.topo)
    s.c.θ .= θ
    w = consistent_velocities!(zeros(n_nodes(s.topo)), cl, s.c, s.ds, s.topo, 0.0)
    @test vec(r.w) ≈ w rtol = 1e-12
    @test maximum(abs, r.c.r_multiplier) < 1e-14
end

@testset "a column of more than one dimension: the balance rows equal the line's: $(D)D" for D in
                                                                                             (
    2,
    3,
)
    z = [0.0, 0.1, 0.25, 0.45, 0.7, 1.0]
    width = 0.3
    mesh = D == 2 ? box_mesh([0.0, width], z) : box_mesh([0.0, width], [0.0, 1.0], z)
    θ = [0.3, -0.1, 0.5, 0.2, 0.4]
    s = _state(mesh)
    cl = BalanceRowClosure(s.topo)
    @test rank_check(cl, s.topo, s.ds.geometry)
    @test cl.order == collect(1:5)
    s.c.θ .= θ
    w = consistent_velocities!(zeros(D * n_nodes(s.topo)), cl, s.c, s.ds, s.topo, 0.0)
    line = _state(line_mesh(z; cross_section = D == 2 ? width : width * 1.0))
    lc = BalanceRowClosure(line.topo)
    line.c.θ .= θ
    w1 = consistent_velocities!(zeros(6), lc, line.c, line.ds, line.topo, 0.0)
    W = reshape(w, D, :)
    @test norm(W[1:(D-1), :]) == 0
    for (nd, p) in enumerate(mesh.positions)
        level = findfirst(==(p[D]), z)
        @test W[D, nd] ≈ w1[level] rtol = 1e-13 atol = 1e-16
    end
    # The rows vanish at the consistent velocities.
    s.ds.w .= w
    Closures._velocity_rows!(s.c, cl, cl.correction, s.ds, s.topo, 0.0)
    @test maximum(abs, s.c.r_velocity) < 1e-15
    # A mesh of two columns is refused.
    @test_throws ArgumentError BalanceRowClosure(box_mesh(0:0.5:1.0, z).topology)
end

# ============================================================================
# A symmetry tag under a prescribed mesh velocity
# ============================================================================

using Pyrolysis.Assembly: residual!
using Pyrolysis.Integration: setup, consistent_state!

@testset "a prescribed velocity holds a symmetry tag's normal component at every time" begin
    # The function moves the left side outward from t = 0.5 on: the symmetry
    # tag's x components stay zero all the same, in the rows and in the
    # consistent velocities; every other component follows the function.
    w(x, t) = SVector(1e-3 * (t > 0.5 ? 1 + x[2] : x[1]), 2e-4 * x[2] * (1 + t))
    problem(symmetry) = PyrolysisProblem(
        mesh = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]),
        material = Material(
            name = :solid,
            components = (SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0),),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),); symmetry),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    plain = setup(problem(()); use_ale = true, correction = PrescribedCorrection(w))
    @test plain.def.closure.bound === nothing
    cp = setup(problem((:left,)); use_ale = true, correction = PrescribedCorrection(w))
    L = cp.def.layout
    topo = cp.def.setup.topology
    left =
        sort(unique(nd for f in boundary_faces(topo, :left) for nd in topo.faces[f].nodes))
    @test cp.def.closure.bound == [(nd, 1) for nd in left]
    for t in (0.2, 0.8)
        u = copy(cp.u0)
        consistent_state!(u, cp.def, cp.ws, t)
        for nd = 1:n_nodes(topo)
            x = SVector(u[position_index(L, nd, 1)], u[position_index(L, nd, 2)])
            v = w(x, t)
            @test u[velocity_index(L, nd, 1)] === (nd in left ? 0.0 : v[1])
            @test u[velocity_index(L, nd, 2)] == v[2]
        end
        # The rows at velocities that follow the function everywhere: zero but
        # on the held components, where they are the velocity itself.
        for nd = 1:n_nodes(topo)
            x = SVector(u[position_index(L, nd, 1)], u[position_index(L, nd, 2)])
            u[velocity_index(L, nd, 1)] = w(x, t)[1]
        end
        du = zeros(length(u))
        residual!(du, u, cp.def, t, cp.ws)
        for nd = 1:n_nodes(topo)
            r = du[velocity_index(L, nd, 1)]
            @test r == (nd in left ? u[velocity_index(L, nd, 1)] : 0.0)
            @test du[velocity_index(L, nd, 2)] == 0.0
        end
        t > 0.5 && @test all(nd -> u[velocity_index(L, nd, 1)] != 0, left)
    end
end

# ============================================================================
# The axis of a meridian section under each closure
# ============================================================================

# The nodes of the axis faces of `topo`, sorted.
_axis_nodes(topo) = sort(unique(nd for f in axis_faces(topo) for nd in topo.faces[f].nodes))

# A char-forming solid whose condensed volume changes as it reacts.
function _charring()
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 0.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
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

# Under the potential closure the radial component of every axis node is not
# free, so its velocity is exactly zero; the reaction's change of volume
# moves the side radially all the same.
function _axis_under_the_potential_closure()
    problem = PyrolysisProblem(
        mesh = box_mesh(
            [0.0, 0.003, 0.007, 0.01],
            [0.0, 0.002, 0.005, 0.01];
            coordinates = Cylindrical(),
        ),
        material = _charring(),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
        T_initial = x -> 700.0,
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 1.0),
    )
    # The bottom pinned, the top a slip wall in z.
    cp = setup(problem; use_ale = true, slip = (:top => 2,))
    L = cp.def.layout
    topo = cp.def.setup.topology
    cl = cp.def.closure
    @test cl isa PotentialClosure
    axis = _axis_nodes(topo)
    @test axis == [1, 5, 9, 13]
    @test all(nd -> !cl.free[2*nd-1], axis)
    u = copy(cp.u0)
    for i = 1:n_cells(L)
        u[energy_index(L, i)] *= 1.02 + 0.01 * sin(i)
    end
    consistent_state!(u, cp.def, cp.ws, 0.5)
    residual!(zeros(length(u)), u, cp.def, 0.5, cp.ws)
    w = cp.ws.derived.w
    @test all(nd -> w[2*nd-1] === 0.0, axis)
    @test any(nd -> !(nd in axis) && w[2*nd-1] != 0, 1:n_nodes(topo))
    # The axis nodes between the pinned bottom and the slip top move along it.
    @test all(nd -> w[2*nd] != 0, axis[2:(end-1)])
end

@testset "the potential closure holds the axis nodes' radial component at zero" begin
    _axis_under_the_potential_closure()
end

# The function moves the axis outward from t = 0.5 on: the axis nodes' radial
# components stay zero all the same, in the rows and in the consistent
# velocities; every other component follows the function. A planar box of the
# same coordinates holds none.
function _axis_under_a_prescribed_velocity()
    w(x, t) = SVector(1e-3 * (t > 0.5 ? 1 + x[2] : x[1]), 2e-4 * x[2] * (1 + t))
    problem(coordinates) = PyrolysisProblem(
        mesh = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]; coordinates),
        material = Material(
            name = :solid,
            components = (SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0),),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    plain = setup(problem(Planar()); use_ale = true, correction = PrescribedCorrection(w))
    @test plain.def.closure.bound === nothing
    cp = setup(problem(Cylindrical()); use_ale = true, correction = PrescribedCorrection(w))
    L = cp.def.layout
    topo = cp.def.setup.topology
    axis = _axis_nodes(topo)
    @test axis == [1, 5, 9]
    @test cp.def.closure.bound == [(nd, 1) for nd in axis]
    for t in (0.2, 0.8)
        u = copy(cp.u0)
        consistent_state!(u, cp.def, cp.ws, t)
        for nd = 1:n_nodes(topo)
            x = SVector(u[position_index(L, nd, 1)], u[position_index(L, nd, 2)])
            v = w(x, t)
            @test u[velocity_index(L, nd, 1)] === (nd in axis ? 0.0 : v[1])
            @test u[velocity_index(L, nd, 2)] == v[2]
        end
        # The rows at velocities that follow the function everywhere: zero but
        # on the axis nodes' radial components, where they are the velocity
        # itself.
        for nd = 1:n_nodes(topo)
            x = SVector(u[position_index(L, nd, 1)], u[position_index(L, nd, 2)])
            u[velocity_index(L, nd, 1)] = w(x, t)[1]
        end
        du = zeros(length(u))
        residual!(du, u, cp.def, t, cp.ws)
        for nd = 1:n_nodes(topo)
            r = du[velocity_index(L, nd, 1)]
            @test r == (nd in axis ? u[velocity_index(L, nd, 1)] : 0.0)
            @test du[velocity_index(L, nd, 2)] == 0.0
        end
        t > 0.5 && @test all(nd -> u[velocity_index(L, nd, 1)] != 0, axis)
    end
end

@testset "a prescribed velocity holds the axis nodes' radial component at every time" begin
    _axis_under_a_prescribed_velocity()
end

# One column of cells from the axis to the side under a uniform strain rate
# θ: the rows hold every radial component at zero, and the cross sections,
# each the disc of radius R, rise at the axial velocity θ z.
function _axis_column()
    R = 0.004
    z = [0.0, 0.001, 0.0025, 0.0045, 0.007, 0.01]
    problem = PyrolysisProblem(
        mesh = box_mesh([0.0, R], z; coordinates = Cylindrical()),
        material = Material(
            name = :solid,
            components = (SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0),),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(problem; use_ale = true, closure = :balance)
    cl = cp.def.closure
    @test cl isa BalanceRowClosure
    topo = cp.def.setup.topology
    @test length(_axis_nodes(topo)) == length(z)
    ds, c = cp.ws.derived, cp.ws.contributions
    θ = 0.7
    c.θ .= θ
    W = reshape(
        consistent_velocities!(zeros(2 * n_nodes(topo)), cl, c, ds, topo, 0.0),
        2,
        :,
    )
    @test all(iszero, W[1, :])
    for (nd, p) in enumerate(problem.mesh.positions)
        @test abs(W[2, nd] - θ * p[2]) <= 1e-12 * θ * z[end]
    end
end

@testset "a column from the axis to the side: no radial motion, the axial velocity θ z" begin
    _axis_column()
end
