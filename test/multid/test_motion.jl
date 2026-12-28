using Test
using LinearAlgebra
using StaticArrays
using Random: Xoshiro
using ForwardDiff: Dual, Partials, partials, value
using OrdinaryDiffEq: ODEFunction, ODEProblem, DiscreteCallback
import OrdinaryDiffEq
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.States: state_length
using Pyrolysis.Assembly: Assembly, residual!, buffers
using Pyrolysis.ColoredJacobian
using Pyrolysis.Integration: setup, integrate, rodas5p_policy, default_linear_solver

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# The integrator the package runs on a mesh of `topology`: Rodas5P with the
# colored Jacobian, the time derivative by finite differences and the mesh's
# linear solver.
_rodas5p(topology) = rodas5p_policy(default_linear_solver(topology)).alg

const _L = 0.01

# One inert solid at rest on a smoothly distorted square of `n × n` cells.
function _uniform(n; ξ = 600.0)
    s = SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 0.3)
    inside(x) = SVector(
        x[1] + 0.0006sin(π * x[1] / _L) * sin(2π * x[2] / _L),
        x[2] + 0.0006sin(π * x[2] / _L) * sin(2π * x[1] / _L),
    )
    mesh = box_mesh(
        range(0.0, _L; length = n + 1),
        range(0.0, _L; length = n + 1);
        transform = inside,
    )
    adiabatic = AdiabaticBC()
    return PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :uniform, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = adiabatic,
                bottom = adiabatic,
                left = adiabatic,
                right = adiabatic,
            ),
        ),
        T_initial = x -> 500.0,
        ξ_initial = [x -> ξ],
        tspan = (0.0, 10.0),
    )
end

# A fixed-step Rodas5P integration of a set-up problem from `u0`.
function _integrate(cp, dt; u0 = cp.u0, tspan = (0.0, 10.0))
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    f = ODEFunction{true}(
        (du, u, p, t) -> residual!(du, u, def, t, ws);
        mass_matrix = mass_matrix(def.layout),
        jac = (J, u, p, t) -> (jacobian!(J, cj, u, t); nothing),
        jac_prototype = jac_prototype(cj),
    )
    sol = OrdinaryDiffEq.solve(
        ODEProblem(f, copy(u0), tspan),
        _rodas5p(def.setup.topology);
        dt,
        adaptive = false,
    )
    @test sol.retcode == OrdinaryDiffEq.ReturnCode.Success
    return sol
end

# The derived state of `cp` at `u`.
_derived(cp, u) = (derive!(cp.ws.derived, u, cp.def.layout, cp.def.setup); cp.ws.derived)

# A uniform stretch of the mesh over the solid at rest: the 2D volumes are
# quadratic in the positions, so the free stream holds to the integrator's
# order, as on a cylinder.
_stretch(t) = 1 - 0.15 * (1 - cos(2π * t / 20))
const _compress = (x, t) -> (-0.15 * (2π / 20) * sin(2π * t / 20) / _stretch(t)) * x

@testset "free stream under a uniform stretch: the integrator's order" begin
    errors = Float64[]
    for dt in (0.8, 0.4, 0.2)
        cp = setup(
            _uniform(6);
            use_ale = true,
            correction = PrescribedCorrection(_compress),
            abstol = 1e-12,
            reltol = 1e-12,
        )
        sol = _integrate(cp, dt)
        layout = cp.def.layout
        top = position_index(layout, n_nodes(layout), 2)
        @test sol.u[end][top] ≈ cp.u0[top] * _stretch(10.0) rtol = 1e-6
        ξ_err, T_err = 0.0, 0.0
        for u in sol.u
            ds = _derived(cp, u)
            ξ_err = max(ξ_err, maximum(abs, ds.ξ[1, :] ./ 600 .- 1))
            T_err = max(T_err, maximum(abs, ds.T .- 500))
        end
        @test T_err <= 1e-10
        push!(errors, ξ_err)
    end
    orders = log2.(errors[1:2] ./ errors[2:3])
    @info "2D free-stream error under a uniform stretch" errors orders
    @test errors[3] > 1e-11
    @test all(>(3.5), orders)
end

# An interior motion that leaves the outline in place, over a history pair
# that varies across the square: the inventories cross the faces, and the
# column sums, so the mass-weighted mean, stay put.
const _swirl =
    (x, t) -> 2e-4 * sin(π * x[1] / _L) * sin(π * x[2] / _L) * SVector(cos(0.3t), sin(0.3t))

@testset "the history pair's mass-weighted mean under a prescribed motion" begin
    cp = setup(
        _uniform(6);
        use_ale = true,
        correction = PrescribedCorrection(_swirl),
        history = true,
        abstol = 1e-12,
        reltol = 1e-10,
    )
    layout = cp.def.layout
    n = n_cells(layout)
    u0 = copy(cp.u0)
    g = cp.ws.derived.geometry
    for i = 1:n
        M = u0[history_index(layout, i, 2)]
        @test M ≈ u0[mass_index(layout, i, 1)]
        χ = 0.5 + 0.4 * sin(2π * g.cell_center[i][1] / _L) * g.cell_center[i][2] / _L
        u0[history_index(layout, i, 1)] = χ * M
    end
    sol = _integrate(cp, 0.5; u0)
    G(u) = sum(u[history_index(layout, i, 1)] for i = 1:n)
    M(u) = sum(u[history_index(layout, i, 2)] for i = 1:n)
    m(u) = sum(u[mass_index(layout, i, 1)] for i = 1:n)
    moved = maximum(
        abs(sol.u[end][history_index(layout, i, 1)] - u0[history_index(layout, i, 1)])
        for i = 1:n
    )
    @test moved > 1e-6 * G(u0) / n
    for u in sol.u
        @test G(u) ≈ G(u0) rtol = 1e-13
        @test M(u) ≈ M(u0) rtol = 1e-13
        @test m(u) ≈ m(u0) rtol = 1e-13
        @test G(u) / M(u) ≈ G(u0) / M(u0) rtol = 1e-13
    end
end

# One inert solid at rest on `mesh`, every side adiabatic but the axis, which takes no
# condition.
function _inert(mesh)
    s = SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 0.3)
    tags = filter(!=(:axis), boundary_tags(mesh.topology))
    return PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :inert, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{Tuple(tags)}(Tuple(AdiabaticBC() for _ in tags)),
        ),
        T_initial = x -> 400.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
end

# A single skewed cell whose node velocities follow a linear field `v = L x`:
# the cell's mean velocity gradient is `L` exactly, and its deformation
# gradient's row is `L F`. The closure derives the node velocities from its
# multipliers, so the field is written over the derived ones and the
# deformation rows are evaluated alone. The cell of the meridian section has a side on
# the axis: the mean of its gradient is the section's, with no hoop term beside it.
@testset "the deformation gradient's row carries L F: $(name)" for (name, D, coordinates) in
                                                                   (
    ("2D", 2, Planar()),
    ("3D", 3, Planar()),
    ("2D, beside the axis of a meridian section", 2, Cylindrical()),
)
    shear(x) =
        D == 3 ? SVector(x[1] + 0.4x[3], x[2] - 0.2x[3] + 0.1x[1], 0.9x[3]) :
        coordinates isa Planar ? SVector(x[1] + 0.4x[2], 0.9x[2] + 0.1x[1]) :
        SVector(x[1] * (1 + 0.4x[2]), 0.9x[2] + 0.1x[1])
    sides = ntuple(_ -> [0.0, 1.0], D)
    mesh = box_mesh(sides...; transform = shear, coordinates)
    cp = setup(_inert(mesh); use_ale = true, closure = :potential, deformation = true)
    layout = cp.def.layout
    u = copy(cp.u0)
    @test [u[deformation_index(layout, 1, a, b)] for a = 1:D, b = 1:D] == I(D)
    L =
        D == 2 ? (@SMatrix [0.3 -0.7; 0.2 0.5]) :
        (@SMatrix [0.3 -0.7 0.1; 0.2 0.5 -0.4; 0.6 0.0 -0.2])
    F =
        D == 2 ? (@SMatrix [1.1 0.2; -0.1 0.9]) :
        (@SMatrix [1.1 0.2 0.0; -0.1 0.9 0.3; 0.05 0.0 1.2])
    for a = 1:D, b = 1:D
        u[deformation_index(layout, 1, a, b)] = F[a, b]
    end
    du = zeros(state_length(layout))
    residual!(du, u, cp.def, 0.0, cp.ws)
    ds = cp.ws.derived
    for (nd, x) in enumerate(mesh.positions), k = 1:D
        ds.w[D*(nd-1)+k] = (L*x)[k]
    end
    fill!(du, 0.0)
    Assembly._deformation_rows!(du, ds, layout, cp.def.setup.topology)
    Ḟ = [du[deformation_index(layout, 1, a, b)] for a = 1:D, b = 1:D]
    @test Ḟ ≈ L * F atol = 1e-14
end

# The end of the meridian runs, a whole number of each of their steps.
const _T_END = 9.6

# One inert solid at rest on the meridian section of a cylinder, `n × n`
# cells from the axis, its interior smoothly distorted (the axis kept at
# r = 0), every side but the axis adiabatic.
function _uniform_meridian(n)
    s = SolidComponent(:s, ρ = 800.0, c = 1000.0, k = 0.3)
    inside(x) = SVector(
        x[1] + 0.0006sin(π * x[1] / _L) * sin(2π * x[2] / _L),
        x[2] + 0.0006sin(π * x[2] / _L) * sin(2π * x[1] / _L),
    )
    mesh = box_mesh(
        range(0.0, _L; length = n + 1),
        range(0.0, _L; length = n + 1);
        transform = inside,
        coordinates = Cylindrical(),
        pinned = (),
    )
    adiabatic = AdiabaticBC()
    return PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :uniform, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = (right = adiabatic, bottom = adiabatic, top = adiabatic),
        ),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 600.0],
        tspan = (0.0, _T_END),
    )
end

# A node velocity that varies in time and is not affine, read at the node's
# current position: its radial component is r times a factor, so zero on the
# axis.
_pulse(t) = 0.02 * (1 + 0.8sin(0.4t))
const _swell =
    (x, t) ->
        _pulse(t) * SVector(
            x[1] * (1 + 0.5sin(π * x[2] / _L)),
            0.5 * (0.3_L * sin(π * x[1] / _L) + x[2]^2 / _L),
        )

# Under the prescribed velocity the meridian section grows over the solid at
# rest. The uniform state's largest departure at the end, over every cell's
# temperature and mass per volume, falls at the integrator's order at the
# three steps, each above round-off; the axis nodes, whose radial velocity
# setup holds at zero, end exactly on the axis.
function _meridian_free_stream(energy)
    errors = Float64[]
    for dt in (0.8, 0.4, 0.2)
        cp = setup(
            _uniform_meridian(6);
            use_ale = true,
            correction = PrescribedCorrection(_swell),
            energy_state = energy,
            abstol = 1e-12,
            reltol = 1e-12,
        )
        layout = cp.def.layout
        topo = cp.def.setup.topology
        axis = unique(nd for f in axis_faces(topo) for nd in topo.faces[f].nodes)
        @test length(axis) == 7
        V0 = copy(_derived(cp, cp.u0).geometry.cell_volume)
        sol = _integrate(cp, dt; tspan = (0.0, _T_END))
        u = sol.u[end]
        @test all(nd -> u[position_index(layout, nd, 1)] == 0.0, axis)
        ds = _derived(cp, u)
        @test minimum(ds.geometry.cell_volume ./ V0) > 1.5
        push!(errors, max(maximum(abs, ds.ξ ./ 600 .- 1), maximum(abs, ds.T ./ 500 .- 1)))
    end
    orders = log2.(errors[1:2] ./ errors[2:3])
    @info "free-stream error on a moving meridian section, $(energy) form" errors orders
    @test all(>(1e-11), errors)
    @test all(>=(4.5), orders)
end

@testset "free stream on a moving meridian section with axis cells: the integrator's order, $(energy) form" for energy in
                                                                                                                (
    :temperature,
    :enthalpy,
)
    _meridian_free_stream(energy)
end

# ============================================================================
# The deformation gradient of a meridian section
# ============================================================================

# The entries of the deformation gradient of cell `i` of a mesh of two dimensions, of a
# state or of its rate.
_deformation(u, layout, i) = SMatrix{2,2}(
    ntuple(e -> u[deformation_index(layout, i, (e - 1) % 2 + 1, (e - 1) ÷ 2 + 1)], 4),
)

# The meridian section of `n × n` cells from the axis, its nodes smoothly displaced by up
# to 0.9 mm and its outline straight: the nodes of a side move along it, those of the axis
# at r = 0. The cells tend to parallelograms as `n` grows.
function _distorted_section(n)
    displaced(x) = SVector(
        x[1] + 0.0009sin(π * x[1] / _L) * sin(2π * x[2] / _L),
        x[2] + 0.0009sin(π * x[2] / _L) * sin(2π * x[1] / _L + 0.7),
    )
    nodes = range(0.0, _L; length = n + 1)
    return box_mesh(
        nodes,
        nodes;
        transform = displaced,
        coordinates = Cylindrical(),
        pinned = (),
    )
end

# The same section with each inner node displaced at random by up to a quarter of a
# cell's side along each axis, whatever `n`.
function _shaken_section(n)
    h = _L / n
    d = rand(Xoshiro(1), SVector{2,Float64}, n + 1, n + 1)
    function displaced(x)
        i, j = round(Int, x[1] / h) + 1, round(Int, x[2] / h) + 1
        inner = 1 < i <= n && 1 < j <= n
        return inner ? x + h / 4 * (2 * d[i, j] .- 1) : x
    end
    nodes = range(0.0, _L; length = n + 1)
    return box_mesh(
        nodes,
        nodes;
        transform = displaced,
        coordinates = Cylindrical(),
        pinned = (),
    )
end

# An inert solid on `mesh`, whose mesh moves with it and which carries its deformation
# gradient.
_carrying(mesh, energy = :temperature) = setup(
    _inert(mesh);
    energy_state = energy,
    use_ale = true,
    closure = :potential,
    deformation = true,
)

# The deformation rows of the prepared problem `cp` of two dimensions at its initial
# state, where the deformation gradient is the identity, with the node velocities `v(nd)`
# written over the derived ones and the mesh moving with the solid: each cell's rows are
# its velocity gradient.
function _row_gradients(cp, v)
    layout, topo = cp.def.layout, cp.def.setup.topology
    du = zeros(state_length(layout))
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    ds = cp.ws.derived
    for nd = 1:n_nodes(topo), k = 1:2
        ds.w[2*(nd-1)+k] = v(nd)[k]
    end
    fill!(ds.c, 0.0)
    fill!(du, 0.0)
    Assembly._deformation_rows!(du, ds, layout, topo)
    return [_deformation(du, layout, i) for i = 1:n_cells(topo)]
end

# Every node moves by the same velocity along the axis. The gradient is formed from
# differences of the node velocities, each zero in every bit, so the rows are.
function _rigid_translation(energy)
    for n in (4, 8, 16, 32)
        cp = _carrying(_distorted_section(n), energy)
        @test length(axis_faces(cp.def.setup.topology)) == n
        rows = _row_gradients(cp, nd -> SVector(0.0, 1e-3))
        @test length(rows) == n^2
        @test all(L -> all(iszero, L), rows)
    end
end

@testset "a rigid translation along the axis gives the cells of a meridian section no velocity gradient: $(energy) form" for energy in
                                                                                                                             (
    :temperature,
    :enthalpy,
)
    _rigid_translation(energy)
end

# At the linear velocities `v = b + G x` the function's value and the deformation rows
# are `G`, in the cells beside the axis as in the others.
function _linear_velocities(mesh, energy)
    cp = _carrying(mesh, energy)
    topo = cp.def.setup.topology
    g = cp.ws.derived.geometry
    rng = Xoshiro(3)
    from_function, from_rows = 0.0, 0.0
    for _ = 1:20
        G = 2 * rand(rng, SMatrix{2,2,Float64}) .- 1
        b = _L * (2 * rand(rng, SVector{2,Float64}) .- 1)
        v(nd) = b + G * mesh.positions[nd]
        rows = _row_gradients(cp, v)
        off(L) = norm(L - G) / norm(G)
        from_rows = max(from_rows, maximum(off, rows))
        from_function = max(
            from_function,
            maximum(i -> off(cell_velocity_gradient(g, topo, i, v)), 1:n_cells(topo)),
        )
    end
    return (; from_function, from_rows)
end

@testset "the velocity gradient of a meridian section's cell is exact for a linear velocity: $(name)" for (
    name,
    mesh,
) in (
    ("smoothly distorted cells", _distorted_section(8)),
    ("cells shaken by a quarter of their side", _shaken_section(8)),
)
    for energy in (:temperature, :enthalpy)
        (; from_function, from_rows) = _linear_velocities(mesh, energy)
        @info "relative error of the velocity gradient at a linear velocity, $(name), $(energy) form" from_function from_rows
        @test from_function <= 1e-12
        @test from_rows <= 1e-12
    end
end

# A smooth velocity, its radial component zero on the axis, and its gradient.
_smooth_velocity(x) = SVector(
    0.1 * x[1] * cos(150 * x[1]) * (1 + sin(200 * x[2])),
    0.002 * sin(180 * x[1] + 0.3) * cos(170 * x[2]),
)
_smooth_gradient(x) = SMatrix{2,2}(
    0.1 * (cos(150 * x[1]) - 150 * x[1] * sin(150 * x[1])) * (1 + sin(200 * x[2])),
    0.36 * cos(180 * x[1] + 0.3) * cos(170 * x[2]),
    20 * x[1] * cos(150 * x[1]) * cos(200 * x[2]),
    -0.34 * sin(180 * x[1] + 0.3) * sin(170 * x[2]),
)

# The function's value is the gradient at the centre of the cell's bilinear map, the mean
# of its corners, to second order where the cells tend to parallelograms: that is why the
# sections are the smoothly distorted ones. On cells shaken by a share of their side,
# whatever the side, the gradient of a bilinear interpolant is of first order.
@testset "the velocity gradient of a meridian section's cell converges at second order" begin
    errors = map((8, 16, 32, 64)) do n
        mesh = _distorted_section(n)
        topo = mesh.topology
        g = MeshGeometry{Float64}(topo)
        geometry!(g, reduce(vcat, mesh.positions), topo.cross_section, topo)
        v(nd) = _smooth_velocity(mesh.positions[nd])
        maximum(1:n_cells(topo)) do i
            centre = sum(nd -> mesh.positions[nd], topo.cells[i].nodes) / 4
            norm(cell_velocity_gradient(g, topo, i, v) - _smooth_gradient(centre))
        end
    end
    orders = log2.(errors[1:3] ./ errors[2:4])
    @info "the velocity gradient of a meridian section's cell" errors orders
    @test all(>=(1.9), orders[2:3])
end

# A cell's volume is the wedge angle times the area of its section times the radius of the
# section's centroid, so at any node velocities the volume's relative rate is the area's,
# the trace of the velocity gradient, and the radius's. The rates of the volume and of the
# radius are the derivatives of the package's geometry along the node velocities, by
# automatic differentiation: neither reads the velocity gradient. The axis nodes keep to
# the axis.
function _volume_rate(n, energy)
    cp = _carrying(_distorted_section(n), energy)
    layout, topo = cp.def.layout, cp.def.setup.topology
    rng = Xoshiro(7)
    v = [1e-3 * randn(rng, SVector{2,Float64}) for _ = 1:n_nodes(topo)]
    for f in axis_faces(topo), nd in topo.faces[f].nodes
        v[nd] = SVector(0.0, v[nd][2])
    end
    L = _row_gradients(cp, nd -> v[nd])
    T = Dual{Nothing,Float64,1}
    x = T[
        Dual{Nothing}(cp.u0[position_index(layout, nd, k)], v[nd][k]) for
        nd = 1:n_nodes(topo) for k = 1:2
    ]
    g = MeshGeometry{T}(topo)
    geometry!(g, x, topo.cross_section, topo)
    rate(q) = partials(q, 1) / value(q)
    off = maximum(1:n_cells(topo)) do i
        abs(tr(L[i]) + rate(g.cell_center[i][1]) - rate(g.cell_volume[i]))
    end
    largest = maximum(norm, L)
    relative = off / largest
    @info "trace of the velocity gradient against the volume's rate, $(n) × $(n), $(energy) form" relative
    @test off <= 1e-12 * largest
end

@testset "at any node velocities the trace of the velocity gradient and the rate of the centroid's radius sum to the volume's rate: $(n) × $(n)" for n in
                                                                                                                                                     (
    4,
    8,
    16,
)
    foreach(energy -> _volume_rate(n, energy), (:temperature, :enthalpy))
end

# The deformation rows of a planar mesh as `src/Assembly/residual.jl` writes them: each
# cell's velocity gradient is the sum over its faces' sweep vectors over its volume.
function _sweep_rows!(
    du,
    ds::DerivedState{NC,T,<:MeshGeometry{D}},
    layout::StateLayout,
    topo,
) where {NC,T,D}
    g = ds.geometry
    @inbounds for i = 1:n_cells(layout)
        L = zero(SMatrix{D,D,T})
        for f in topo.cells[i].faces
            σ = topo.faces[f].cells[1] == i ? 1 : -1
            nodes = topo.faces[f].nodes
            for q in eachindex(nodes)
                v = SVector{D,T}(
                    ntuple(k -> ds.w[D*(nodes[q]-1)+k] - ds.c[D*(nodes[q]-1)+k], Val(D)),
                )
                L += σ * (v * g.face_sweep[q, f]')
            end
        end
        F = SMatrix{D,D,T}(ntuple(e -> ds.F[e, i], Val(D * D)))
        Ḟ = (L / ds.V_eval[i]) * F
        for b = 1:D, a = 1:D
            du[deformation_index(layout, i, a, b)] = Ḟ[a, b]
        end
    end
    return nothing
end

# On a distorted slab, at dual numbers of `N` partials: the geometry follows the seeded
# state, and the node velocities, the mesh velocities and the deformation gradients are
# written over the derived ones.
function _planar_rows(N, energy)
    inside(x) = SVector(
        x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
        x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
    )
    mesh = box_mesh(
        range(0.0, 0.02; length = 6),
        range(0.0, 0.01; length = 5);
        transform = inside,
    )
    cp = _carrying(mesh, energy)
    layout, topo = cp.def.layout, cp.def.setup.topology
    T = Dual{Nothing,Float64,N}
    rng = Xoshiro(1)
    seeded(x, scale) = T(x, Partials(ntuple(_ -> scale * randn(rng), N)))
    u = [seeded(x, 1.0) for x in cp.u0]
    ds, _ = buffers(cp.ws, cp.def, T)
    derive!(ds, u, layout, cp.def.setup)
    for (field, scale) in ((ds.w, 1e-3), (ds.c, 1e-4), (ds.F, 1.0)), k in eachindex(field)
        field[k] = seeded(scale * randn(rng), scale)
    end
    own, written = zeros(T, length(u)), zeros(T, length(u))
    Assembly._deformation_rows!(own, ds, layout, topo)
    _sweep_rows!(written, ds, layout, topo)
    rows = [deformation_index(layout, i, a, b) for i = 1:n_cells(topo) for a = 1:2, b = 1:2]
    @test all(!iszero, value.(own[rows]))
    @test isequal(value.(own), value.(written))
    @test isequal(Tuple.(partials.(own)), Tuple.(partials.(written)))
end

# The rows of a planar mesh keep the sum they are written as: the same terms summed in
# another form agree to round-off, and the derivatives then differ in their last bits. No
# other test reads those bits.
@testset "the deformation rows of a planar section are the sum over its faces' sweep vectors in every bit" begin
    for energy in (:temperature, :enthalpy), N in (1, 3, 8, 12)
        _planar_rows(N, energy)
    end
end

# A wood that chars to half its volume, on a section under fluxes on two of its sides.
# `:axial` and `:radial` name the direction of the columns of a meridian section from the
# axis, `:planar` the slab of the axial section's nodes; `:free` is a meridian section to
# be moved under the potential closure, no node of its outer side held.
function _charring(member)
    wood = SolidComponent(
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
    material = Material(
        name = :wood,
        components = (wood, char, gas),
        reactions = (
            Reaction(
                :pyrolysis,
                1 => (2, 3);
                A = 1e10,
                E = 1.5e5,
                h = -3e5,
                yields = (0.15, 0.85),
            ),
        ),
    )
    nodes(n, side) = range(0.0, side; length = n + 1)
    flux(q) = RadiativeFluxBC(q) + RadiativeBC(T_inf = 300.0)
    heated(q) = flux(q) + ConvectiveBC(h = 10.0, T_inf = 300.0)
    if member === :free
        return PyrolysisProblem(
            mesh = box_mesh(nodes(8, 0.02), nodes(8, 0.01); coordinates = Cylindrical()),
            material = material,
            bc_set = BoundaryConditionSet(
                thermal = (top = heated(5e4), right = heated(5e4)),
            ),
            T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
            ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
            tspan = (0.0, 20.0),
        )
    end
    mesh =
        member === :radial ?
        box_mesh(nodes(8, 0.01), nodes(4, 0.01); coordinates = Cylindrical(), columns = 1) :
        box_mesh(
            nodes(4, 0.02),
            nodes(8, 0.01);
            coordinates = member === :planar ? Planar() : Cylindrical(),
        )
    thermal =
        member === :radial ? (right = heated(2e4),) : (top = heated(2e4), right = flux(1e4))
    return PyrolysisProblem(
        mesh = mesh,
        material = material,
        bc_set = BoundaryConditionSet(; thermal),
        T_initial = x -> 600.0 + 3e3 * x[1] + 4e3 * x[2],
        ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.5],
        tspan = (0.0, 40.0),
    )
end

# The derivative at its centre of the bilinear map of the cell with corners `p`.
_map_gradient(p) = hcat(p[2] - p[1] + p[4] - p[3], p[3] - p[1] + p[4] - p[2]) / 2

const _CHARRING = (
    axial = "axial columns",
    radial = "radial columns",
    planar = "axial columns on a planar section",
    free = "a meridian section under the potential closure with a free side",
)

# Where the mesh moves with the solid a cell's deformation gradient is `J(t) J(0)⁻¹`, `J`
# the derivative of its bilinear map at its centre, and the determinant of that times the
# hoop stretch is the ratio of its volume to its volume at the start; on a planar section
# the determinant alone is. Both are read at every accepted state in every cell. They are
# identities of the equations in time, linear in the state, which the integrator keeps to
# round-off whatever its tolerance, so neither falls with it: the linear solve of a moving
# mesh counts the gradients among the mesh's unknowns, whose rows its preconditioner
# solves exactly. The bound of 1e-11 was set after both were measured, at about 1e-13: it
# is ten times the 1e-12 the suite takes for a round-off identity at one state, for a
# quantity carried along a whole solve.
function _volume_ratio(member, reltol, energy)
    problem = _charring(member)
    cp = setup(
        problem;
        energy_state = energy,
        use_ale = true,
        closure = member === :free ? :potential : :column,
        deformation = true,
        reltol,
        abstol = 1e-2 * reltol,
    )
    states = [copy(cp.u0)]
    recorder = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> push!(states, copy(integrator.u));
        save_positions = (false, false),
    )
    sol = integrate(cp; callback = recorder)
    @test sol.retcode === :Success
    @test length(states) == sol.statistics.accepted + 1
    layout, topo = cp.def.layout, cp.def.setup.topology
    metrics(x) = geometry!(MeshGeometry{Float64}(topo), x, topo.cross_section, topo)
    corners(g, i) = map(nd -> g.node_position[nd], topo.cells[i].nodes)
    start = metrics(reduce(vcat, problem.mesh.positions))
    volume_off, gradient_off, least = 0.0, 0.0, 1.0
    for u in states
        g = metrics([u[position_index(layout, nd, k)] for nd = 1:n_nodes(topo) for k = 1:2])
        for i = 1:n_cells(topo)
            F = _deformation(u, layout, i)
            ratio = g.cell_volume[i] / start.cell_volume[i]
            hoop = topo isa MeridianTopology ? hoop_stretch(g, start, i) : 1.0
            map_ratio = _map_gradient(corners(g, i)) / _map_gradient(corners(start, i))
            volume_off = max(volume_off, abs(det(F) * hoop / ratio - 1))
            gradient_off = max(gradient_off, norm(F - map_ratio))
            least = min(least, ratio)
        end
    end
    steps = length(states) - 1
    @info "deformation gradient along a solve, $(member), reltol = $(reltol), $(energy) form" volume_off gradient_off least steps
    @test least <= 0.6
    @test volume_off <= 1e-11
    @test gradient_off <= 1e-11
end

@testset "the deformation gradient's determinant times the hoop stretch is the volume ratio along a reacting solve: $(_CHARRING[member]), reltol = $(reltol), $(energy) form" for (
        member,
        reltol,
    ) in (
        _fast() ? ((:axial, 1e-6), (:planar, 1e-6)) :
        Tuple((m, r) for m in keys(_CHARRING) for r in (1e-4, 1e-6, 1e-8))
    ),
    energy in (:temperature, :enthalpy)

    _volume_ratio(member, reltol, energy)
end

# One residual and one colored Jacobian allocate nothing where the deformation rows are
# in the state, measured inside a function after a first call of each.
function _allocations(cp; t = 0.0)
    u = copy(cp.u0)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, t, cp.ws)
    jacobian!(J, cp.jacobian, u, t)
    jacobian!(J, cp.jacobian, u, t)
    return (
        @allocated(residual!(du, u, cp.def, t, cp.ws)),
        @allocated(jacobian!(J, cp.jacobian, u, t)),
    )
end

@testset "no allocations with the deformation rows on a moving meridian section: $(energy) form" for energy in
                                                                                                     (
    :temperature,
    :enthalpy,
)
    cp = setup(
        _charring(:axial);
        energy_state = energy,
        use_ale = true,
        closure = :column,
        deformation = true,
    )
    @test has_deformation(cp.def.layout)
    @test _allocations(cp) == (0, 0)
end
