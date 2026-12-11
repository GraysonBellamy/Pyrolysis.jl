using Test
using LinearAlgebra
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: MeshGeometry
using Pyrolysis.States
using Pyrolysis.States: StateLayout, state_length
using Pyrolysis.Kernels
using Pyrolysis.Kernels: Contributions, reset!, contribute!
using Pyrolysis.Properties: guarded_harmonic_mean

_rot(θ) = @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)]
_rot3(θ, ϕ) =
    (@SMatrix [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]) *
    (@SMatrix [1 0 0; 0 cos(ϕ) -sin(ϕ); 0 sin(ϕ) cos(ϕ)])
_tensor(θ) = _rot(θ) * SMatrix{2,2}(Diagonal(SVector(4.0, 1.0))) * _rot(θ)'
_tensor3(θ, ϕ) = _rot3(θ, ϕ) * SMatrix{3,3}(Diagonal(SVector(4.0, 1.0, 2.0))) * _rot3(θ, ϕ)'

_shear(x::SVector{2}) = SVector(x[1] + 0.3x[2], x[2])
_shear(x::SVector{3}) = SVector(x[1] + 0.3x[3], x[2] - 0.2x[3], x[3])
_wave(x::SVector{2}) =
    SVector(x[1] + 0.08sin(π * x[1]) * sin(2π * x[2]), x[2] + 0.06sin(2π * x[1]) * x[2])

function _bent()
    m = box_mesh(0:0.5:1.0, 0:0.5:1.0, 0:0.5:1.0; transform = _shear)
    p = copy(m.positions)
    p[14] += SVector(0.1, -0.07, 0.05)
    cells = [m.topology.cells[i].nodes for i = 1:n_cells(m.topology)]
    return cell_mesh(
        p,
        cells;
        tag = (i, k, s) -> ((:left, :right), (:front, :back), (:bottom, :top))[k][s+1],
    )
end

# A single solid at uniform density on `mesh` with cell temperatures
# `T(center)`: the derived state, the conduction kernel with every cell's
# tensor `A` (one for all, or a function of the center), the contributions
# after it ran, and the thermal boundary kernel sharing its tensors. Given
# `factor`, a function of the center, the cells' conductivities are set to it
# before the kernel runs.
function _conduction(mesh, T, A; k = 2.0, factor = nothing)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = k)
    material = Material(name = :solid, components = (s,), reactions = ())
    topo = mesh.topology
    D = length(first(mesh.positions))
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, reduce(vcat, mesh.positions), 1.0, topo)
    n = n_cells(topo)
    m0 = reshape(1000.0 .* g0.cell_volume, 1, n)
    reference = CellReference(mesh, m0, material; reltol = 1e-6, threshold = 1e-2)
    setup = StateSetup(topo, material, reference, nothing)
    layout = StateLayout(1, topo, TemperatureState())
    T0 = [T(g0.cell_center[i]) for i = 1:n]
    ds = DerivedState{Float64}(layout, setup, copy(T0))
    u = zeros(state_length(layout))
    for i = 1:n
        u[mass_index(layout, i, 1)] = m0[1, i]
        u[energy_index(layout, i)] = T0[i]
    end
    derive!(ds, u, layout, setup)
    factor === nothing || (ds.k_physical .= [factor(g0.cell_center[i]) for i = 1:n])
    tensor =
        A === nothing ? nothing :
        A isa Function ? [A(g0.cell_center[i]) for i = 1:n] : fill(A, n)
    kernel = ConductionKernel(topo, g0; tensor)
    c = Contributions{Float64}(1, 0, n, n_faces(topo), n_nodes(topo), D)
    reset!(c)
    contribute!(c, kernel, ds, topo, material, 0.0)
    tags = boundary_tags(topo)
    bc_set = BoundaryConditionSet(
        thermal = NamedTuple{Tuple(tags)}(Tuple(AdiabaticBC() for _ in tags)),
    )
    boundary = ThermalBoundaryKernel(topo, g0, bc_set; tensor)
    return (; material, topo, ds, c, kernel, boundary, g = ds.geometry)
end

# Interior and boundary fluxes of the linear field T = T₀ + b·x against the
# exact −n·K·b, and the cells' gradients against b.
function _linear_errors(mesh, A, b; k = 2.0)
    T(x) = 600.0 + dot(b, x)
    r = _conduction(mesh, T, A; k)
    (; topo, ds, c, g) = r
    D = length(b)
    scale = k * opnorm(Matrix(A)) * norm(b)
    interior, boundary, temperature, gradient = 0.0, 0.0, 0.0, 0.0
    for i = 1:n_cells(topo)
        gradient = max(gradient, norm(cell_gradient(c, Val(D), i) - b))
    end
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        n = g.face_normal[f]
        if nb != 0
            d_o = center_to_face_distance(g, topo, f, o)
            d_n = center_to_face_distance(g, topo, f, nb)
            K = guarded_harmonic_mean(k, k, d_o, d_n) * A
            interior = max(interior, abs(c.F_energy[f] + dot(n, K * b)))
        else
            exact = -dot(n, k * A * b)
            Tf = T(g.face_center[f])
            q, Ts = boundary_energy_flux(
                DirichletThermalBC(Tf),
                f,
                r.boundary,
                c,
                ds,
                topo,
                r.material,
                0.0,
            )
            boundary = max(boundary, abs(q - exact))
            @test Ts == Tf
            q, Ts = boundary_energy_flux(
                HeatFluxBC(-exact),
                f,
                r.boundary,
                c,
                ds,
                topo,
                r.material,
                0.0,
            )
            @test q == exact
            temperature = max(temperature, abs(Ts - Tf))
        end
    end
    return (
        interior = interior / scale,
        boundary = boundary / scale,
        temperature,
        gradient = gradient / norm(b),
    )
end

@testset "linear fields: exact fluxes with a rotated diag(4, 1) on $name" for (
    name,
    mesh,
) in (
    ("a sheared quadrilateral mesh", box_mesh(0:0.25:1.0, 0:0.2:1.0; transform = _shear)),
    ("a distorted quadrilateral mesh", box_mesh(0:0.2:1.0, 0:0.25:1.0; transform = _wave)),
)
    b = SVector(300.0, -200.0)
    for θ in (π / 6, π / 2)
        e = _linear_errors(mesh, _tensor(θ), b)
        @test e.interior < 1e-13
        @test e.boundary < 1e-13
        @test e.temperature < 1e-10
        @test e.gradient < 1e-12
    end
end

@testset "linear fields: exact fluxes with a rotated diag(4, 1, 2) on $name" for (
    name,
    mesh,
) in (
    ("sheared hexahedra", box_mesh(0:0.5:1.0, 0:0.5:1.0, 0:0.25:1.0; transform = _shear)),
    ("hexahedra with bent faces", _bent()),
)
    b = SVector(300.0, -200.0, 150.0)
    for (θ, ϕ) in ((π / 6, π / 5), (π / 2, 0.0))
        e = _linear_errors(mesh, _tensor3(θ, ϕ), b)
        @test e.interior < 1e-13
        @test e.boundary < 1e-13
        @test e.temperature < 1e-10
        @test e.gradient < 1e-12
    end
end

@testset "the cross part carries what the two-point part misses" begin
    mesh = box_mesh(0:0.25:1.0, 0:0.2:1.0; transform = _shear)
    b = SVector(300.0, -200.0)
    A = _tensor(π / 6)
    r = _conduction(mesh, x -> 600.0 + dot(b, x), A)
    (; topo, ds, g) = r
    worst = 0.0
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        nb == 0 && continue
        n = g.face_normal[f]
        d_o = center_to_face_distance(g, topo, f, o)
        d_n = center_to_face_distance(g, topo, f, nb)
        K = guarded_harmonic_mean(2.0, 2.0, d_o, d_n) * A
        two_point = -dot(n, K * n) * (ds.T[nb] - ds.T[o]) / (d_o + d_n)
        worst = max(worst, abs(two_point + dot(n, K * b)) / abs(dot(n, K * b)))
    end
    @test worst > 0.1
end

@testset "a column one cell wide: finite gradients, no cross flux on rectangles" begin
    mesh = box_mesh(0:1.0, 0:0.2:1.0)
    b = SVector(0.0, -200.0)
    r = _conduction(mesh, x -> 600.0 + dot(b, x), SMatrix{2,2}(1.0I))
    (; topo, c) = r
    for i = 1:n_cells(topo)
        ∇T = cell_gradient(c, Val(2), i)
        @test all(isfinite, ∇T)
        @test ∇T[2] ≈ b[2] rtol = 1e-7
    end
    @test all(
        f -> topo.faces[f].cells[2] == 0 || c.F_energy[f] ≈ 2.0 * 200.0,
        1:n_faces(topo),
    )
end

# ============================================================================
# Material interfaces
# ============================================================================

_sym(M) = (M + M') / 2
_shear2(s) = x -> SVector(x[1] + s * x[2], x[2])
_shear3(s) = x -> SVector(x[1] + s * x[2] + 0.3s * x[3], x[2], x[3])
const _Ra = _rot(27π / 180) * SMatrix{2,2}(Diagonal(SVector(4.0, 1.0))) * _rot(27π / 180)'
const _Rb = _rot(-19π / 180) * SMatrix{2,2}(Diagonal(SVector(3.0, 1.0))) * _rot(-19π / 180)'
const _A1 = _sym(_tensor3(π / 6, π / 5))
const _A2 = _sym(
    _rot3(-π / 7, π / 9) *
    SMatrix{3,3}(Diagonal(SVector(3.0, 1.0, 1.5))) *
    _rot3(-π / 7, π / 9)',
)

# A field affine on either side of the plane `n·x = c₀`, with the tangential
# gradient `t` and the normal flux `q` common to both sides: continuous in
# temperature and normal flux, `K₁` where `n·x < c₀` and `K₂` beyond. Returns
# the field, the gradient under a tensor, and the side test.
function _transmission_field(n, c0, K1, K2; t, q = 5.0)
    t = t - dot(t, n) * n
    grad(K) = t + n * ((-q - dot(n, K * t)) / dot(n, K * n))
    first_side(x) = dot(n, x) < c0
    T(x) = 500.0 + dot(t, x) + (dot(n, x) - c0) * dot(n, grad(first_side(x) ? K1 : K2))
    return T, grad, first_side
end

# The largest interior-face flux error and cell-gradient error of the kernel
# on the transmission field across the plane through `origin` with normal `n`,
# the conductivity `k₁ A₁` on its first side and `k₂ A₂` beyond, relative to
# the largest exact flux and gradient.
function _interface_errors(mesh, n, origin, (A1, k1), (A2, k2); t)
    T, grad, first_side = _transmission_field(n, dot(n, origin), k1 * A1, k2 * A2; t)
    r = _conduction(
        mesh,
        T,
        x -> first_side(x) ? A1 : A2;
        factor = x -> first_side(x) ? k1 : k2,
    )
    (; topo, c, g) = r
    K(i) = first_side(g.cell_center[i]) ? k1 * A1 : k2 * A2
    D = length(n)
    flux, flux_scale, gradient, gradient_scale = 0.0, 0.0, 0.0, 0.0
    for i = 1:n_cells(topo)
        exact = grad(K(i))
        gradient = max(gradient, norm(cell_gradient(c, Val(D), i) - exact))
        gradient_scale = max(gradient_scale, norm(exact))
    end
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        nb == 0 && continue
        exact = -dot(g.face_normal[f], K(o) * grad(K(o)))
        flux = max(flux, abs(c.F_energy[f] - exact))
        flux_scale = max(flux_scale, abs(exact))
    end
    return (flux = flux / flux_scale, gradient = gradient / gradient_scale)
end

@testset "piecewise-affine fields across a planar interface: exact on $(name), shear $(s)" for (
        name,
        pair1,
        pair2,
    ) in (
        ("a 100× scalar jump with one rotated tensor", (_Ra, 1.0), (_Ra, 100.0)),
        ("a rotated-tensor jump", (_Ra, 1.0), (_Rb, 100.0)),
        (
            "I against diag(100, 1)",
            (SMatrix{2,2}(1.0I), 1.0),
            (SMatrix{2,2}(Diagonal(SVector(100.0, 1.0))), 1.0),
        ),
    ),
    s in (0.0, 0.35)

    mesh = box_mesh(0:1.0:4.0, 0:1.0:4.0; transform = _shear2(s))
    e = _interface_errors(
        mesh,
        normalize(SVector(1.0, -s)),
        SVector(2.0, 0.0),
        pair1,
        pair2;
        t = SVector(1.0, 1.0),
    )
    @test e.flux < 1e-12
    @test e.gradient < 1e-12
end

@testset "piecewise-affine fields across a planar interface: exact on sheared hexahedra with $(name), shear $(s)" for (
        name,
        pair1,
        pair2,
    ) in (
        ("a 100× scalar jump", (_A1, 1.0), (_A1, 100.0)),
        ("a rotated-tensor jump", (_A1, 1.0), (_A2, 100.0)),
    ),
    s in (0.0, 0.35)

    mesh = box_mesh(0:1.0:4.0, 0:1.0:4.0, 0:1.0:2.0; transform = _shear3(s))
    e = _interface_errors(
        mesh,
        normalize(SVector(1.0, -s, -0.3s)),
        SVector(2.0, 0.0, 0.0),
        pair1,
        pair2;
        t = SVector(1.0, 1.0, -0.5),
    )
    @test e.flux < 1e-12
    @test e.gradient < 1e-12
end

# Two interfaces meeting: K∇T = (0, 1) everywhere, the flux along every face
# normal −n₂, on 4×4 unit squares.
@testset "the $(name): exact" for (name, K, T) in (
    (
        "ridge between two sheared tensors",
        x -> x[1] < 2 ? (@SMatrix [1.0 -2.0; -2.0 5.0]) : (@SMatrix [1.0 2.0; 2.0 5.0]),
        x -> 500.0 + x[2] - 2abs(x[1] - 2),
    ),
    (
        "junction of four materials",
        x -> begin
            a = x[1] < 2 ? 2.0 : -2.0
            b = x[2] < 2 ? 1.0 : 3.0
            @SMatrix [1.0 -a/b; -a/b 1/b+(a/b)^2]
        end,
        x -> 500.0 - 2abs(x[1] - 2) + (x[2] < 2 ? x[2] : 2 + 3(x[2] - 2)),
    ),
)
    r = _conduction(box_mesh(0:1.0:4.0, 0:1.0:4.0), T, K; factor = x -> 1.0)
    (; topo, c, g) = r
    worst = 0.0
    for f = 1:n_faces(topo)
        topo.faces[f].cells[2] == 0 && continue
        worst = max(worst, abs(c.F_energy[f] + g.face_normal[f][2]))
    end
    @test worst < 1e-12
end

# Whether `x` is the point `y`, up to the round-off of computed centroids.
_at(x, y) = norm(x - y) < 1e-12

# The cell centered at `x`.
_cell(r, x) = only(i for i = 1:n_cells(r.topo) if _at(r.g.cell_center[i], x))

# The face between the center of 3×3 unit squares and its right neighbour,
# whose conductivity is `ε` times the others'.
function _insulating(ε)
    T(x) = 600.0 + 30x[1] - 20x[2] + 5x[1] * x[2]
    r = _conduction(
        box_mesh(0:1.0:3.0, 0:1.0:3.0),
        T,
        _Ra;
        factor = x -> _at(x, SVector(2.5, 1.5)) ? ε : 1.0,
    )
    (; topo, c) = r
    i, j = _cell(r, SVector(1.5, 1.5)), _cell(r, SVector(2.5, 1.5))
    f = only(f for f in topo.cells[i].faces if j in topo.faces[f].cells)
    return (; r, i, j, f, q = c.F_energy[f], ∇T = cell_gradient(c, Val(2), i))
end

@testset "an insulating neighbour: the face flux vanishes with it, the gradient is continuous through the limit row" begin
    fluxes = [abs(_insulating(ε).q) / ε for ε in (1e-3, 1e-6, 1e-9)]
    @test maximum(fluxes) < 2 * minimum(fluxes)
    zero_limit = _insulating(0.0)
    @test zero_limit.q == 0
    for k in (zero_limit.r.c.F_energy, zero_limit.r.c.gradient)
        @test all(isfinite, k)
    end
    # The two cells share one dimensionless tensor, so the neighbour's normal
    # conductivity is ε times the cell's: through the switch to the limit row,
    # and from above the switch to zero.
    τ = Pyrolysis.Kernels.INSULATING_NEIGHBOUR
    above, below = _insulating(τ * (1 + 1e-6)), _insulating(τ * (1 - 1e-6))
    scale = norm(above.∇T)
    @test norm(above.∇T - below.∇T) < 1e-9 * scale
    @test norm(_insulating(1e-11).∇T - zero_limit.∇T) < 1e-9 * scale
end

@testset "an insulating cell at the boundary: no conducted heat, its trace pinned" begin
    T(x) = 600.0 + 30x[1] - 20x[2]
    r = _conduction(
        box_mesh(0:1.0:3.0, 0:1.0:3.0),
        T,
        _Ra;
        factor = x -> _at(x, SVector(0.5, 0.5)) ? 0.0 : 1.0,
    )
    (; topo, ds, c, boundary, material) = r
    i = _cell(r, SVector(0.5, 0.5))
    @test all(isfinite, c.F_energy) && all(isfinite, c.gradient)
    for f in topo.cells[i].faces
        if topo.faces[f].cells[2] == 0
            @test boundary_conductivity(boundary, c, ds, topo, f) == 0
            for (bc, T_s) in (
                (HeatFluxBC(1e4), ds.T[i]),
                (DirichletThermalBC(350.0), 350.0),
                (AdiabaticBC(), ds.T[i]),
                (RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0), ds.T[i]),
            )
                q, Ts = boundary_energy_flux(bc, f, boundary, c, ds, topo, material, 0.0)
                @test q == 0
                @test Ts == T_s
                c.T_face[f] = Ts
                @test conducted_flux(boundary, c, ds, topo, f) == 0
            end
        else
            @test c.F_energy[f] == 0
        end
    end
end

# The center of 3×3 unit squares with K = I, its x-neighbours under
# [1 c; c 1+c²] and its y-neighbours under [1+c² c; c 1]: the neighbours'
# images are collinear at c = 2, where no fit over them determines the
# gradient.
function _collinear(c)
    Kx = @SMatrix [1.0 c; c 1+c^2]
    Ky = @SMatrix [1+c^2 c; c 1.0]
    K(x) =
        _at(x, SVector(0.5, 1.5)) || _at(x, SVector(2.5, 1.5)) ? Kx :
        _at(x, SVector(1.5, 0.5)) || _at(x, SVector(1.5, 2.5)) ? Ky : SMatrix{2,2}(1.0I)
    r = _conduction(
        box_mesh(0:1.0:3.0, 0:1.0:3.0),
        x -> 600.0 + 30x[1] - 20x[2] + 5x[1] * x[2],
        K;
        factor = x -> 1.0,
    )
    ∇T = cell_gradient(r.c, Val(2), _cell(r, SVector(1.5, 1.5)))
    return (; ∇T, support = gradient_support(r.kernel, r.ds, r.topo))
end

# The center's regularized fit in BigFloat, from the closed-form images of its
# neighbours, (1, −c/2), (−1, c/2), (−c/2, 1) and (c/2, −1), and the
# temperature differences of the field of `_collinear`.
function _collinear_reference(c)
    c = BigFloat(c)
    data = (
        (SVector(1, -c / 2), 37.5),
        (SVector(-1, c / 2), -37.5),
        (SVector(-c / 2, 1), -12.5),
        (SVector(c / 2, -1), 12.5),
    )
    M = sum(d * d' / dot(d, d) for (d, _) in data)
    b = sum(ΔT * d / dot(d, d) for (d, ΔT) in data)
    x = det(M) / (tr(M) / 2)^2
    span, support = Pyrolysis.Kernels.GRADIENT_SPAN, Pyrolysis.Kernels.GRADIENT_SUPPORT
    s = clamp((support - x) / (support - span), 0, 1)
    λ = Pyrolysis.Kernels.GRADIENT_REGULARIZATION * tr(M) * s^2 * (3 - 2s)
    return (M + λ * I) \ b
end

# At c = 2, and where the normalized determinant of the center's fit crosses
# GRADIENT_SPAN: the gradient is the regularized fit, and it converges to its
# value there from either side, at a one-sided rate that matches the centered
# one; a step in the regularization or a wrong value at the point itself would
# grow the quotients as the inverse halfwidth.
@testset "neighbour images that turn collinear: a continuous gradient, and the cell is reported" begin
    for c in (2.0, 2sqrt((1 - 1e-3) / (1 + 1e-3)))
        at = _collinear(c).∇T
        @test at ≈ Float64.(_collinear_reference(c)) rtol = 1e-6
        for h in (1e-5, 1e-7, 1e-9)
            above, below = _collinear(c + h).∇T, _collinear(c - h).∇T
            centered = norm(above - below) / 2h
            @test norm(above - at) / h ≈ centered rtol = 0.02
            @test norm(at - below) / h ≈ centered rtol = 0.02
        end
    end
    at = _collinear(2.0)
    @test all(isfinite, at.∇T)
    @test at.support.cells >= 1
    @test at.support.worst < 1e-12
    @test _collinear(0.0).support.cells == 0
end

# The frozen rate matrix of the kernel at unit heat capacity per volume.
function _rate_matrix(r)
    (; topo, ds, c, g, kernel, material) = r
    n = n_cells(topo)
    R = zeros(n, n)
    for j = 1:n
        ds.T .= 0.0
        ds.T[j] = 1.0
        reset!(c)
        contribute!(c, kernel, ds, topo, material, 0.0)
        for f = 1:n_faces(topo)
            o, nb = topo.faces[f].cells
            nb == 0 && continue
            q = c.F_energy[f] * g.face_area[f]
            R[o, j] -= q / g.cell_volume[o]
            R[nb, j] += q / g.cell_volume[nb]
        end
    end
    return R
end

# Bound preservation is a separate property: rotated anisotropy gives negative
# coupling coefficients. The record below documents them; it asserts only
# conservation.
@testset "monotonicity record: $(name)" for (name, mesh, K) in (
    (
        "a uniform diag(4, 1) rotated by 30° on 5×5 unit squares",
        box_mesh(0:1.0:5.0, 0:1.0:5.0),
        x -> _rot(π / 6) * SMatrix{2,2}(Diagonal(SVector(4.0, 1.0))) * _rot(π / 6)',
    ),
    (
        "an SPD checkerboard on 4×4 unit squares",
        box_mesh(0:1.0:4.0, 0:1.0:4.0),
        x ->
            isodd(floor(Int, x[1]) + floor(Int, x[2])) ? (@SMatrix [1.0 -1.5; -1.5 4.0]) :
            (@SMatrix [4.0 1.5; 1.5 1.0]),
    ),
)
    R = _rate_matrix(_conduction(mesh, x -> 600.0, K; factor = x -> 1.0))
    off = [R[i, j] for i in axes(R, 1) for j in axes(R, 2) if i != j]
    @info "monotonicity record: $(name)" negative = count(<(-1e-12), off) of = length(off) most_negative =
        minimum(off)
    @test maximum(abs, sum(R; dims = 1)) < 1e-12
    @test maximum(abs, sum(R; dims = 2)) < 1e-12
end

# ============================================================================
# A steady manufactured solution
# ============================================================================

using SparseArrays
using Pyrolysis.Assembly: residual!, VolumetricSources
using Pyrolysis.ColoredJacobian: jacobian!, jac_prototype
using Pyrolysis.Integration: setup

# T = 300 + 100 sin(πx) sin(πy) on the unit square, held at 300 K on every
# face, under the conductivity k A, A = R diag(4, 1) Rᵀ rotated by 30°, on a
# distorted mesh: the field, its source, the tensor and the distortion are the
# verification suite's (V-MMS-06 integrates the same problem to its steady
# state).
include(joinpath(@__DIR__, "..", "verification", "exact", "planar_mms.jl"))

function _poisson_error(n)
    s = SolidComponent(:s, ρ = PLANAR_MMS_ρ, c = PLANAR_MMS_c, k = PLANAR_MMS_k)
    held = DirichletThermalBC(300.0)
    problem = PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 1.0; length = n + 1),
            range(0.0, 1.0; length = n + 1);
            transform = planar_mms_square,
            fixed = true,
        ),
        material = Material(name = :conductor, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = (left = held, right = held, bottom = held, top = held),
        ),
        T_initial = x -> 300.0,
        ξ_initial = [x -> PLANAR_MMS_ρ],
        tspan = (0.0, 1.0),
    )
    cp = setup(
        problem;
        tensor = PLANAR_MMS_K,
        sources = VolumetricSources(nothing, planar_mms_source),
    )
    layout = cp.def.layout
    rows = [energy_index(layout, i) for i = 1:n_cells(layout)]
    u = copy(cp.u0)
    du = zeros(length(u))
    J = jac_prototype(cp.jacobian)
    for _ = 1:2
        residual!(du, u, cp.def, 0.0, cp.ws)
        jacobian!(J, cp.jacobian, u, 0.0)
        u[rows] .-= J[rows, rows] \ du[rows]
    end
    residual!(du, u, cp.def, 0.0, cp.ws)
    @test maximum(abs, du[rows]) <=
          1e-8 * maximum(abs, planar_mms_source(SVector(0.5, 0.5), 0.0))
    g = cp.ws.derived.geometry
    e = [u[rows[i]] - planar_mms_T(g.cell_center[i]) for i = 1:n_cells(layout)]
    return sqrt(sum(e .^ 2 .* g.cell_volume) / sum(g.cell_volume)), maximum(abs, e)
end

@testset "a steady manufactured solution with a rotated tensor on a distorted mesh: second order" begin
    errors = [_poisson_error(n) for n in (8, 16, 32, 64)]
    l2 = first.(errors)
    linf = last.(errors)
    orders = log2.(l2[1:(end-1)] ./ l2[2:end])
    @info "steady manufactured solution at 8, 16, 32 and 64 cells a side" l2 =
        join(l2, ", ") linf = join(linf, ", ") orders = join(orders, ", ")
    @test all(>=(1.9), orders)
    # The largest error is one-sided at the coarsest pair and second order once
    # the mesh resolves the distortion.
    @test log2(linf[end-1] / linf[end]) >= 1.9
end

# ============================================================================
# Material interfaces through setup
# ============================================================================

using Pyrolysis.ColoredJacobian: dense_jacobian, missing_entries, compare_entries
using Pyrolysis.Kernels: find_kernel
using Pyrolysis.Outputs: PyrolysisSolution, SolverStatistics
using ForwardDiff

const _mixed = (
    left = DirichletThermalBC(350.0),
    right = HeatFluxBC(1e3),
    bottom = AdiabaticBC(),
    top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),
)
const _convective = (
    left = DirichletThermalBC(350.0),
    right = HeatFluxBC(1e3),
    bottom = AdiabaticBC(),
    top = ConvectiveBC(h = 10.0, T_inf = 300.0),
)
const _insulated = (
    left = AdiabaticBC(),
    right = AdiabaticBC(),
    bottom = AdiabaticBC(),
    top = AdiabaticBC(),
)

# A solid of conductivity `k` (a number or a function of temperature) under
# the per-cell tensors `tensor` on `mesh` at the temperatures `T`, under the
# thermal conditions `thermal` (by default held at 350 K on the left, given
# 1 kW/m² on the right, insulated below and heated radiatively above), set up
# with `options`.
function _interface_setup(
    mesh,
    tensor;
    k = 1.0,
    T = x -> 500.0 + 30x[1] - 20x[2] + 5x[1] * x[2],
    thermal = _mixed,
    energy = :temperature,
    options...,
)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = k)
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :solid, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(; thermal),
        T_initial = T,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    return setup(problem; energy_state = energy, tensor, options...)
end

# The residual of a set-up problem at its initial state, with its
# contributions.
function _residual(cp; t = 0.0)
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, t, cp.ws)
    return du, cp.ws.contributions
end

@testset "two unit squares, I against diag(100, 1): the series-resistance flux" begin
    mesh = box_mesh([0.0, 1.0, 2.0], [0.0, 1.0])
    tags = boundary_tags(mesh.topology)
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(
            name = :solid,
            components = (SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0),),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{Tuple(tags)}(Tuple(AdiabaticBC() for _ in tags)),
        ),
        T_initial = x -> x[1] < 1 ? 300.0 : 400.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(
        problem;
        tensor = x ->
            x[1] < 1 ? SMatrix{2,2}(1.0I) : SMatrix{2,2}(Diagonal(SVector(100.0, 1.0))),
    )
    _, c = _residual(cp)
    topo = mesh.topology
    f = only(f for f = 1:n_faces(topo) if topo.faces[f].cells[2] != 0)
    @test c.F_energy[f] ≈ -100 / (0.5 / 1 + 0.5 / 100) rtol = 1e-12
    @test c.F_energy[f] ≈ -198.019801980 rtol = 1e-11
end

# (k, A) and (s k, A/s) are one complete tensor: the residual and every face
# flux are the same, below the conductivity floor of the line as above it.
@testset "the residual reads the complete tensor only: k = $k" for k in (1e-7, 1e-5, 1.0)
    mesh = box_mesh(0:0.25:1.0, 0:0.25:1.0; transform = _shear2(0.35))
    A(x) = x[1] - 0.35x[2] < 0.5 ? _Ra : _Rb
    interior = [f for f = 1:n_faces(mesh.topology) if mesh.topology.faces[f].cells[2] != 0]
    du_ref, c_ref = _residual(_interface_setup(mesh, A; k, thermal = _convective))
    F_ref = copy(c_ref.F_energy)
    for s in (1e-2, 1e2)
        du, c = _residual(
            _interface_setup(mesh, x -> A(x) / s; k = s * k, thermal = _convective),
        )
        @test maximum(abs, du - du_ref) <= 1e-12 * maximum(abs, du_ref)
        @test maximum(abs, c.F_energy[interior] - F_ref[interior]) <=
              1e-12 * maximum(abs, F_ref[interior])
        @test maximum(abs, c.F_energy - F_ref) <= 1e-12 * maximum(abs, F_ref)
    end
end

# Central differences of the residual over every column.
function _central_differences(cp, u; t = 0.0)
    J = zeros(length(u), length(u))
    du_p, du_m, v = similar(u), similar(u), copy(u)
    for j in eachindex(u)
        h = max(1e-7 * abs(u[j]), 1e-9)
        v[j] = u[j] + h
        residual!(du_p, v, cp.def, t, cp.ws)
        v[j] = u[j] - h
        residual!(du_m, v, cp.def, t, cp.ws)
        J[:, j] .= (du_p .- du_m) ./ (2h)
        v[j] = u[j]
    end
    return J
end

# The dense Jacobian holds its nonzeros inside the pattern, equals the colored
# Jacobian per entry and central differences to their truncation error.
function _derivatives(cp; t = 0.0)
    u = cp.u0
    Jd = dense_jacobian(cp.def, cp.ws, u, t)
    J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, t)
    @test all(isfinite, Jd)
    @test isempty(missing_entries(Jd, cp.jacobian.pattern))
    @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
    @test compare_entries(Jd, _central_differences(cp, u; t); rtol = 1e-6).passed
    return Jd
end

# Allocations of one residual and one colored Jacobian after warm-up, measured
# inside a function.
function _allocations(cp; t = 0.0)
    u = copy(cp.u0)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, t, cp.ws)
    jacobian!(J, cp.jacobian, u, t)
    jacobian!(J, cp.jacobian, u, t)
    return (
        @allocated(residual!(du, u, cp.def, t, cp.ws)),
        @allocated(jacobian!(J, cp.jacobian, u, t))
    )
end

const _kT = T -> 1.0 + 0.002 * (T - 500.0)

# Without a tensor the cells' tensors are the identity: the kernels compute
# the identity's fluxes, gradients and boundary conduction.
@testset "no tensor is the identity in the kernels: $name" for (name, mesh) in (
    ("waved quadrilaterals", box_mesh(0:0.25:1.0, 0:0.2:1.0; transform = _wave)),
    ("sheared hexahedra", box_mesh(0:0.5:1.0, 0:0.5:1.0, 0:0.5:1.0; transform = _shear)),
    ("a bent hexahedron", _bent()),
)
    D = length(first(mesh.positions))
    T(x) = 600.0 + 40x[1] - 25x[end] + 30x[1] * x[end]
    plain = _conduction(mesh, T, nothing)
    given = _conduction(mesh, T, SMatrix{D,D}(1.0I))
    @test plain.kernel.tensor === nothing
    @test plain.boundary.tensor === nothing
    @test plain.c.F_energy == given.c.F_energy
    @test plain.c.gradient == given.c.gradient
    topo = plain.topo
    for f = 1:n_faces(topo)
        topo.faces[f].cells[2] == 0 || continue
        bc = DirichletThermalBC(T(plain.g.face_center[f]) + 5.0)
        flux(r) = boundary_energy_flux(bc, f, r.boundary, r.c, r.ds, topo, r.material, 0.0)
        @test flux(plain) == flux(given)
        @test boundary_conductivity(plain.boundary, plain.c, plain.ds, topo, f) ==
              boundary_conductivity(given.boundary, given.c, given.ds, topo, f)
    end
    @test gradient_support(plain.kernel, plain.ds, topo) ==
          gradient_support(given.kernel, given.ds, topo)
end

@testset "a line's conductivity is the scalar of its cells" begin
    mesh = uniform_mesh(0.01, 4)
    topo = mesh.topology
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, reduce(vcat, mesh.positions), 1.0, topo)
    @test_throws ArgumentError ConductionKernel(
        topo,
        g0;
        tensor = fill(SMatrix{1,1}(1.0), 4),
    )
    bc_set = BoundaryConditionSet(thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()))
    @test_throws ArgumentError ThermalBoundaryKernel(
        topo,
        g0,
        bc_set;
        tensor = fill(SMatrix{1,1}(1.0), 4),
    )
    kernel = ConductionKernel(topo, g0)
    @test kernel.tensor === nothing
    @test kernel isa ConductionKernel{Nothing,false}
end

# A problem set up without a tensor and the same problem with the identity
# for every cell have one residual and one Jacobian, fixed and moving.
@testset "no tensor is the identity through setup: $(name), $(energy) form" for (
        name,
        moving,
    ) in (
        ("fixed mesh", false),
        ("potential closure", true),
    ),
    energy in (:temperature, :enthalpy)

    mesh = box_mesh(0:0.25:1.0, 0:0.25:1.0; transform = _shear2(0.35), fixed = !moving)
    options = moving ? (use_ale = true, slip = (:left => 1, :right => 1)) : (;)
    plain = _interface_setup(mesh, nothing; k = _kT, energy, options...)
    given = _interface_setup(mesh, SMatrix{2,2}(1.0I); k = _kT, energy, options...)
    @test find_kernel(ConductionKernel, plain.def.kernels).tensor === nothing
    @test plain.jacobian.pattern == given.jacobian.pattern
    u0 = plain.u0
    @test u0 == given.u0
    for u in (u0, u0 .* (1 .+ 1e-3 .* sin.(1:length(u0))))
        du_plain, du_given = zeros(length(u)), zeros(length(u))
        residual!(du_plain, u, plain.def, 0.5, plain.ws)
        residual!(du_given, u, given.def, 0.5, given.ws)
        @test all(isfinite, du_plain)
        @test du_plain == du_given
        J_plain = jacobian!(jac_prototype(plain.jacobian), plain.jacobian, u, 0.5)
        J_given = jacobian!(jac_prototype(given.jacobian), given.jacobian, u, 0.5)
        @test nonzeros(J_plain) == nonzeros(J_given)
    end
    _derivatives(plain)
    r, j = _allocations(plain)
    @test r == 0
    @test j == 0
end

@testset "a rotated-tensor jump with k(T), $(name), $(energy) form: derivatives through the images, the pattern, no allocations" for (
        name,
        moving,
    ) in (
        ("fixed mesh", false),
        ("potential closure", true),
    ),
    energy in (:temperature, :enthalpy)

    mesh = box_mesh(0:0.25:1.0, 0:0.25:1.0; transform = _shear2(0.35), fixed = !moving)
    cp = _interface_setup(
        mesh,
        x -> x[1] - 0.35x[2] < 0.5 ? _Ra : 100 * _Rb;
        k = _kT,
        energy,
        (moving ? (use_ale = true, slip = (:left => 1, :right => 1)) : (;))...,
    )
    _derivatives(cp)
    r, j = _allocations(cp)
    @test r == 0
    @test j == 0
end

# The center of 3×3 unit squares in the transition of its regularization:
# its fit's normalized determinant lies between GRADIENT_SPAN and
# GRADIENT_SUPPORT and moves with the temperatures through k(T).
@testset "derivatives through the regularization's transition: $(energy) form" for energy in
                                                                                   (
    :temperature,
    :enthalpy,
)
    Kx = @SMatrix [1.0 2.0; 2.0 5.0]
    Ky = @SMatrix [5.0 2.0; 2.0 1.0]
    K(x) =
        _at(x, SVector(0.5, 1.5)) || _at(x, SVector(2.5, 1.5)) ? Kx :
        _at(x, SVector(1.5, 0.5)) || _at(x, SVector(1.5, 2.5)) ? Ky : SMatrix{2,2}(1.0I)
    cp = _interface_setup(
        box_mesh(0:1.0:3.0, 0:1.0:3.0; fixed = true),
        K;
        k = _kT,
        T = x -> 500.0 + 3x[1] - 2x[2] + 0.5x[1] * x[2],
        energy,
    )
    support = gradient_support(
        find_kernel(ConductionKernel, cp.def.kernels),
        cp.ws.derived,
        cp.def.setup.topology,
    )
    @test support.cells == 1
    @test Pyrolysis.Kernels.GRADIENT_SPAN <
          support.worst <
          Pyrolysis.Kernels.GRADIENT_SUPPORT
    _derivatives(cp)
end

# The right neighbour of the center of 3×3 insulated unit squares conducts `ε`
# times as much: its datum in the center's fit switches to the limit row at
# ε = INSULATING_NEIGHBOUR. Across the switch the Jacobian changes only as
# the neighbour's conductivity does.
@testset "derivatives through the insulating neighbour's limit row" begin
    insulating(ε) = _interface_setup(
        box_mesh(0:1.0:3.0, 0:1.0:3.0; fixed = true),
        x -> _at(x, SVector(2.5, 1.5)) ? ε * _Ra : _Ra;
        thermal = _insulated,
    )
    τ = Pyrolysis.Kernels.INSULATING_NEIGHBOUR
    above, below = insulating(τ * (1 + 1e-6)), insulating(τ * (1 - 1e-6))
    J_above = dense_jacobian(above.def, above.ws, above.u0, 0.0)
    J_below = dense_jacobian(below.def, below.ws, below.u0, 0.0)
    @test compare_entries(J_above, J_below; rtol = 3e-6).passed
    _derivatives(insulating(1e-9))
    _derivatives(insulating(1e-13))
end

# A dual number with one partial, `seed`.
_Seeded(x, seed) = ForwardDiff.Dual{Nothing}(x, seed)

# The center's gradient on 3×3 unit squares under A = I, the cells at the
# temperatures of `_insulating`, with the cell conductivities `k` (plain or
# dual) set before the kernel runs: the right neighbour's normal conductivity
# is then exactly `k[right]/k[center]` times the center's.
function _seeded_gradient(k_center, k_right)
    T = promote_type(typeof(k_center), typeof(k_right))
    mesh = box_mesh(0:1.0:3.0, 0:1.0:3.0)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0)
    material = Material(name = :solid, components = (s,), reactions = ())
    topo = mesh.topology
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, reduce(vcat, mesh.positions), 1.0, topo)
    n = n_cells(topo)
    m0 = reshape(1000.0 .* g0.cell_volume, 1, n)
    setup_ = StateSetup(
        topo,
        material,
        CellReference(mesh, m0, material; reltol = 1e-6, threshold = 1e-2),
        nothing,
    )
    layout = StateLayout(1, topo, TemperatureState())
    T0 = [600.0 + 30x[1] - 20x[2] + 5x[1] * x[2] for x in g0.cell_center]
    ds = DerivedState{T}(layout, setup_, copy(T0))
    u = zeros(T, state_length(layout))
    for i = 1:n
        u[mass_index(layout, i, 1)] = m0[1, i]
        u[energy_index(layout, i)] = T0[i]
    end
    derive!(ds, u, layout, setup_)
    center = only(i for i = 1:n if _at(g0.cell_center[i], SVector(1.5, 1.5)))
    right = only(i for i = 1:n if _at(g0.cell_center[i], SVector(2.5, 1.5)))
    ds.k_physical .= one(T)
    ds.k_physical[center], ds.k_physical[right] = k_center, k_right
    kernel = ConductionKernel(topo, g0; tensor = fill(SMatrix{2,2}(1.0I), n))
    c = Contributions{T}(1, 0, n, n_faces(topo), n_nodes(topo), 2)
    contribute!(c, kernel, ds, topo, material, 0.0)
    return cell_gradient(c, Val(2), center)
end

# Every branch of the fit is chosen on the plain values: a derivative seed of
# either sign, at exactly the insulating cutoff or with both cells insulating,
# differentiates the branch the plain residual takes. At the cutoff that is
# the limit row, which does not read the neighbour's conductivity; above it,
# the image does.
@testset "derivative seeds take the plain branch: $(name)" for (name, k_center, k_right) in
                                                               (
    ("at the insulating cutoff", 1.0, Pyrolysis.Kernels.INSULATING_NEIGHBOUR),
    ("both cells insulating", 0.0, 0.0),
)
    plain = _seeded_gradient(k_center, k_right)
    @test all(isfinite, plain)
    for seed in (-1.0, 0.0, 1.0)
        for (kc, kr) in (
            (_Seeded(k_center, 0.0), _Seeded(k_right, seed)),
            (_Seeded(k_center, seed), _Seeded(k_right, 0.0)),
        )
            seeded = _seeded_gradient(kc, kr)
            @test ForwardDiff.value.(seeded) == plain
            @test all(isfinite, ForwardDiff.partials.(seeded)[k][1] for k = 1:2)
        end
        at_cutoff = _seeded_gradient(_Seeded(k_center, 0.0), _Seeded(k_right, seed))
        @test all(iszero, ForwardDiff.partials.(at_cutoff)[k][1] for k = 1:2)
    end
    if k_center > 0
        above = _seeded_gradient(1.0, _Seeded(k_right * (1 + 1e-3), 1.0))
        @test any(!iszero, ForwardDiff.partials.(above)[k][1] for k = 1:2)
    end
end

# The fields saved at two states of a column one cell wide, the initial one
# and a hotter one: the conductivity normal to the top face is the top cell's
# k(T) times n·A n, unfloored, and every cell's gradient is a regularized fit,
# its neighbours lying along one direction only.
@testset "saved outputs read the assembled quantities: the surface conductivity normal to the face, the gradient support" begin
    A = _rot(π / 3) * SMatrix{2,2}(Diagonal(SVector(4.0, 1.0))) * _rot(π / 3)'
    cp = _interface_setup(box_mesh([0.0, 0.25], 0:0.25:1.0; fixed = true), x -> A; k = _kT)
    layout = cp.def.layout
    hot = copy(cp.u0)
    for i = 1:n_cells(layout)
        hot[energy_index(layout, i)] += 200.0
    end
    statistics = SolverStatistics(;
        accepted = 0,
        rejected = 0,
        rhs_evaluations = 0,
        jacobians = 0,
        linear_solves = 0,
        nonlinear_failures = 0,
        domain_rejections = 0,
        largest_constraint_residual = 0.0,
        invocations = 0,
    )
    sol = PyrolysisSolution(
        cp.problem,
        [0.0, 1.0],
        [cp.u0, hot],
        cp.def,
        cp.ws,
        :Success,
        0.0,
        statistics,
        nothing,
    )
    x = sol.extras
    topo = cp.def.setup.topology
    i = topo.faces[first(boundary_faces(topo, :top))].cells[1]
    @test snapshot_times(sol) == [0.0, 1.0]
    @test x.surface_conductivity ≈ [_kT(snapshot(sol, k).T[i]) * A[2, 2] for k = 1:2] rtol = 1e-12
    @test x.regularized_gradients == [4, 4]
    @test all(<(1e-12), abs.(x.gradient_support))
end

# ============================================================================
# A layered manufactured solution
# ============================================================================

# The plane s = n·x − c₀ = 0 through grid nodes splits the domain into K₁ and
# K₂ (k = 1). With b a bubble vanishing on the outline,
#   T = 300 + 100 [b² + s (γ b − 2 b n·K∇b) / (n·K n)]
# is continuous with continuous normal flux 100 γ b across the plane and 300 K
# on the outline; the source is −tr(K H) / (ρc) from its Hessian H at the cell
# centroid.
struct _Layered{D,L,F,G}
    K1::SMatrix{D,D,Float64,L}
    K2::SMatrix{D,D,Float64,L}
    n::SVector{D,Float64}
    c0::Float64
    bubble::F
    gradb::G
end
_layered_tensor(L::_Layered, x) = dot(L.n, x) < L.c0 ? L.K1 : L.K2
function _layered_exact(L::_Layered, x, K)
    b, s = L.bubble(x), dot(L.n, x) - L.c0
    return 300 + 100 * (b^2 + s * (3b - 2b * dot(L.n, K * L.gradb(x))) / dot(L.n, K * L.n))
end
_layered_exact(L::_Layered, x) = _layered_exact(L, x, _layered_tensor(L, x))
function _layered_source(L::_Layered{D}, x) where {D}
    K = _layered_tensor(L, x)
    H = ForwardDiff.hessian(y -> _layered_exact(L, SVector{D}(y), K), Vector(x))
    return -tr(K * H) / 1e6
end

# The bubble Π sin(π ξₖ) of the reference coordinates ξ = B x, and its gradient.
_bubble(B, x) = prod(sin.(π * (B * x)))
function _bubble_gradient(B, x::SVector{D}) where {D}
    s, c = sin.(π * (B * x)), cos.(π * (B * x))
    return B' * SVector(ntuple(k -> π * c[k] * prod(s[m] for m = 1:D if m != k), Val(D)))
end

# The unit square or cube sheared by `s`, its bubble, and the interface plane
# through the nodes of its reference half.
function _sheared_domain(n, s; D = 2)
    axis = range(0.0, 1.0; length = n + 1)
    shear =
        D == 2 ? (@SMatrix [1.0 s; 0.0 1.0]) :
        (@SMatrix [1.0 s 0.3s; 0.0 1.0 0.0; 0.0 0.0 1.0])
    mesh =
        D == 2 ? box_mesh(axis, axis; transform = _shear2(s), fixed = true) :
        box_mesh(axis, axis, axis; transform = _shear3(s), fixed = true)
    B = inv(shear)
    n = normalize(D == 2 ? SVector(1.0, -s) : SVector(1.0, -s, -0.3s))
    return mesh, x -> _bubble(B, x), x -> _bubble_gradient(B, x), n, n[1] * 0.5
end

# The unit square distorted smoothly inside its outline, keeping the plane
# x₁ = 1/2.
function _distorted_domain(n)
    axis = range(0.0, 1.0; length = n + 1)
    transform(x) = SVector(
        x[1] + 0.04sin(2π * x[1]) * sin(2π * x[2]),
        x[2] + 0.04sin(π * x[2]) * sin(2π * x[1]),
    )
    bubble(x) = sin(π * x[1]) * sin(π * x[2])
    gradb(x) = SVector(π * cos(π * x[1]) * sin(π * x[2]), π * sin(π * x[1]) * cos(π * x[2]))
    mesh = box_mesh(axis, axis; transform, fixed = true)
    return mesh, bubble, gradb, SVector(1.0, 0.0), 0.5
end

# The cell-temperature L² and L∞ errors of the steady state, held at 300 K on
# every face, under the complete tensors K₁ and K₂.
function _layered_error(domain, K1, K2)
    mesh, bubble, gradb, n, c0 = domain
    L = _Layered(K1, K2, n, c0, bubble, gradb)
    tags = Tuple(boundary_tags(mesh.topology))
    held = DirichletThermalBC(300.0)
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(
            name = :conductor,
            components = (SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0),),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{tags}(Tuple(held for _ in tags)),
        ),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(
        problem;
        tensor = x -> _layered_tensor(L, x),
        sources = VolumetricSources(
            nothing,
            (x, t) -> _layered_source(L, ForwardDiff.value.(x)),
        ),
    )
    layout = cp.def.layout
    rows = [energy_index(layout, i) for i = 1:n_cells(layout)]
    u = copy(cp.u0)
    du = zeros(length(u))
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 0.0, cp.ws)
    scale = maximum(abs, du[rows])
    for _ = 1:2
        residual!(du, u, cp.def, 0.0, cp.ws)
        jacobian!(J, cp.jacobian, u, 0.0)
        u[rows] .-= J[rows, rows] \ du[rows]
    end
    residual!(du, u, cp.def, 0.0, cp.ws)
    @test maximum(abs, du[rows]) <= 1e-10 * scale
    g = cp.ws.derived.geometry
    e = [u[rows[i]] - _layered_exact(L, g.cell_center[i]) for i = 1:n_cells(layout)]
    return sqrt(sum(e .^ 2 .* g.cell_volume) / sum(g.cell_volume)), maximum(abs, e)
end

@testset "a layered manufactured solution: second order with $(name) on $(family)" for (
    family,
    domain,
    name,
    K1,
    K2,
    sizes,
) in (
    (
        "sheared quadrilaterals",
        n -> _sheared_domain(n, 0.35),
        "a 100× scalar jump",
        _Ra,
        100 * _Ra,
        (8, 16, 32, 64),
    ),
    (
        "sheared quadrilaterals",
        n -> _sheared_domain(n, 0.35),
        "a rotated-tensor jump",
        _Ra,
        100 * _Rb,
        (8, 16, 32, 64),
    ),
    (
        "distorted quadrilaterals",
        _distorted_domain,
        "a 100× scalar jump",
        _Ra,
        100 * _Ra,
        (8, 16, 32, 64),
    ),
    (
        "distorted quadrilaterals",
        _distorted_domain,
        "a rotated-tensor jump",
        _Ra,
        100 * _Rb,
        (8, 16, 32, 64, 128),
    ),
    (
        "orthogonal quadrilaterals",
        n -> _sheared_domain(n, 0.0),
        "I against diag(1, 100), aligned with the grid",
        SMatrix{2,2}(1.0I),
        SMatrix{2,2}(Diagonal(SVector(1.0, 100.0))),
        (8, 16, 32, 64, 128, 256),
    ),
    (
        "sheared hexahedra",
        n -> _sheared_domain(n, 0.35; D = 3),
        "a 100× scalar jump",
        _A1,
        100 * _A1,
        (4, 8, 16, 32),
    ),
    (
        "sheared hexahedra",
        n -> _sheared_domain(n, 0.35; D = 3),
        "a rotated-tensor jump",
        _A1,
        100 * _A2,
        (4, 8, 16, 32),
    ),
)
    errors = [_layered_error(domain(n), K1, K2) for n in sizes]
    l2, linf = first.(errors), last.(errors)
    orders = log2.(l2[1:(end-1)] ./ l2[2:end])
    finest = log2(linf[end-1] / linf[end])
    @info "layered manufactured solution, $(name) on $(family), $(join(sizes, ", ")) cells a side" l2 =
        join(l2, ", ") orders = join(orders, ", ") finest_linf_order = finest
    @test all(>=(1.9), orders)
    @test finest >= 1.9
end

# ============================================================================
# Symmetry faces: the mirror datum
# ============================================================================

using Pyrolysis.Kernels: _normal_equations

# A 3 × 2 box under the thermal conditions `thermal`, its `:left` a symmetry
# tag unless `symmetry` says otherwise.
function _symmetric_setup(
    mesh;
    tensor = nothing,
    symmetry = (:left,),
    thermal = (top = HeatFluxBC(2e4), right = ConvectiveBC(h = 10.0, T_inf = 300.0)),
    options...,
)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = 1.0)
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :solid, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(; thermal, symmetry),
        T_initial = x -> 500.0 + 30x[1] - 20x[2] + 5x[1] * x[2],
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    return setup(problem; tensor, options...)
end

@testset "the mirror datum: a symmetry face adds n nᵀ to its cell's normal matrix" begin
    mesh = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]; transform = _wave)
    with = _symmetric_setup(mesh)
    without = _symmetric_setup(mesh; symmetry = ())
    kw = find_kernel(ConductionKernel, with.def.kernels)
    k0 = find_kernel(ConductionKernel, without.def.kernels)
    topo = with.def.setup.topology
    @test k0 isa ConductionKernel{<:Any,<:Any,<:Any,Nothing}
    @test k0.mirror === nothing
    @test kw.mirror isa Vector{Bool}
    @test findall(kw.mirror) == sort(boundary_faces(topo, :left))
    # Every residual reads the same derived state on both sides.
    _residual(with)
    _residual(without)
    ds = with.ws.derived
    g = ds.geometry
    for i = 1:n_cells(topo)
        M1, b1 = _normal_equations(kw, ds, topo, i, Float64)
        M0, b0 = _normal_equations(k0, without.ws.derived, topo, i, Float64)
        @test b1 == b0
        added = sum(
            (
                g.face_normal[f] * g.face_normal[f]' for
                f in topo.cells[i].faces if kw.mirror[f]
            );
            init = zero(M0),
        )
        @test M1 ≈ M0 + added rtol = 1e-15
        any(f -> kw.mirror[f], topo.cells[i].faces) || @test M1 == M0
    end
    # The cells away from the plane keep their gradients; a cell on it does not.
    G1, G0 = with.ws.contributions.gradient, without.ws.contributions.gradient
    on = [topo.faces[f].cells[1] for f in boundary_faces(topo, :left)]
    for i = 1:n_cells(topo)
        i in on && continue
        any(j -> j in on, (topo.faces[f].cells[2] for f in topo.cells[i].faces)) && continue
        @test G1[:, i] == G0[:, i]
    end
    @test any(i -> G1[:, i] != G0[:, i], on)
end

@testset "symmetry faces refused where the mirror cannot hold" begin
    box = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0])
    # A normal that is not a principal direction of the cell's tensor.
    @test_throws "not a principal direction" _symmetric_setup(box; tensor = _tensor(π / 6))
    aligned = _symmetric_setup(box; tensor = _tensor(0.0))
    @test find_kernel(ConductionKernel, aligned.def.kernels).mirror isa Vector{Bool}
    # A symmetry tag that also takes a condition, or one the mesh lacks.
    @test_throws "takes no condition" BoundaryConditionSet(
        thermal = (left = AdiabaticBC(),),
        symmetry = (:left,),
    )
    @test_throws "takes no condition" BoundaryConditionSet(
        mass = (left = ImpermeableBC(),),
        symmetry = :left,
    )
    @test_throws ArgumentError _symmetric_setup(box; symmetry = (:middle,))
    # An oblique symmetry face of a moving mesh; the same face on a fixed one.
    slanted = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]; transform = _shear)
    @test_throws "not normal to a coordinate axis" _symmetric_setup(
        slanted;
        use_ale = true,
        slip = (:bottom => 2,),
    )
    @test _symmetric_setup(slanted) isa Pyrolysis.Integration.PreparedProblem
    # Under the balance rows of a column a symmetry face across its axis needs
    # its nodes pinned; on a lateral side it is held already.
    column = box_mesh([0.0, 1.0], [0.0, 0.4, 1.0])
    @test_throws "only on a lateral side" _symmetric_setup(
        column;
        symmetry = (:top,),
        thermal = (right = HeatFluxBC(2e4),),
        use_ale = true,
        closure = :balance,
    )
    @test _symmetric_setup(column; use_ale = true, closure = :balance) isa
          Pyrolysis.Integration.PreparedProblem
    @test _symmetric_setup(
        column;
        symmetry = (:bottom,),
        thermal = (top = HeatFluxBC(2e4),),
        use_ale = true,
        closure = :balance,
    ) isa Pyrolysis.Integration.PreparedProblem
end

@testset "a symmetry tag of a moving mesh holds its normal velocity component" begin
    box = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0])
    cp = _symmetric_setup(box; use_ale = true, slip = (:bottom => 2,))
    cl = cp.def.closure
    topo = cp.def.setup.topology
    left = Set(nd for f in boundary_faces(topo, :left) for nd in topo.faces[f].nodes)
    for nd = 1:n_nodes(topo)
        nd in topo.pinned && continue
        @test cl.free[2*(nd-1)+1] == !(nd in left)
        @test cl.free[2*(nd-1)+2]
    end
end

# ============================================================================
# Symmetry faces: a half domain against the full one
# ============================================================================

using Pyrolysis.Integration: consistent_state!

# The full domain [−W, W] × [0, H] of 2m × n cells and its half x > 0 of m × n
# cells, both moved by a displacement odd across x = 0 in its first component
# and even in its second: the full mesh is its own mirror image, and the plane
# x = 0 stays a straight line of nodes.
const _MW, _MH, _MM, _MN = 0.01, 0.01, 4, 6
const _HALF_X = collect(range(0.0, _MW; length = _MM + 1))
const _FULL_X = [-reverse(_HALF_X[2:end]); _HALF_X]
const _MIRROR_Z = collect(range(0.0, _MH; length = _MN + 1))
_mirrored(x) = SVector(
    x[1] + 0.15 * _MW / _MM * sin(π * x[1] / _MW) * sin(2π * x[2] / _MH),
    x[2] + 0.15 * _MH / _MN * sin(π * x[2] / _MH) * cos(π * x[1] / (2 * _MW)),
)

# Half-domain cell (a, b) is the full domain's cell (m + a, b), its mirror
# image the cell (m + 1 − a, b); half-domain node (a, b) is the full domain's
# node (m + a, b), its mirror image the node (m + 2 − a, b), so that a node on
# the plane is its own image.
const _CELL_IMAGES = [
    (_MM + a + (b - 1) * 2 * _MM, _MM + 1 - a + (b - 1) * 2 * _MM) for b = 1:_MN for
    a = 1:_MM
]
const _NODE_IMAGES = [
    (_MM + a + (b - 1) * (2 * _MM + 1), _MM + 2 - a + (b - 1) * (2 * _MM + 1)) for
    b = 1:(_MN+1) for a = 1:(_MM+1)
]

# diag(4, 1) in the column of cells on either side of the plane, whose normal
# is then a principal direction; elsewhere diag(4, 1) turned by 30° for x > 0
# and by −30° for x < 0, the mirror images of each other.
const _HALF_K = [_sym(_tensor(ix == 1 ? 0.0 : π / 6)) for iz = 1:_MN for ix = 1:_MM]
const _FULL_K = [
    _sym(_tensor(ix in (_MM, _MM + 1) ? 0.0 : ix > _MM ? π / 6 : -π / 6)) for iz =
        1:_MN for ix = 1:(2*_MM)
]

# A char-forming solid whose gas does not move.
_charring() = Material(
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

# The top under a flux even in x; the outer sides convective.
_mirror_flux() =
    RadiativeFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.3 * cos(π * x[1] / _MW)))) +
    RadiativeBC(T_inf = 300.0)
_mirror_side() = ConvectiveBC(h = 15.0, T_inf = 300.0)

# A deck on the nodes `xs` × z under the conditions `thermal` (the bottom
# adiabatic), its temperature even in x.
_mirror_problem(xs, thermal; symmetry = (), fixed = true) = PyrolysisProblem(
    mesh = box_mesh(xs, _MIRROR_Z; transform = _mirrored, fixed),
    material = _charring(),
    bc_set = BoundaryConditionSet(; thermal, symmetry),
    T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1]^2 / _MW,
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
)

# The half domain with its :left a symmetry tag (with `symmetry = ()` an
# adiabatic side like the bottom), and the full domain: fixed, or moving under
# the potential closure with the outer sides slip walls (the symmetry tag holds
# its nodes' first velocity component itself).
function _half_domain(energy; moving = false, symmetry = (:left,))
    problem = _mirror_problem(
        _HALF_X,
        (top = _mirror_flux(), right = _mirror_side());
        symmetry,
        fixed = !moving,
    )
    options = moving ? (use_ale = true, slip = (:right => 1,)) : (;)
    return setup(problem; energy_state = energy, tensor = _HALF_K, options...)
end
function _full_domain(energy; moving = false)
    problem = _mirror_problem(
        _FULL_X,
        (top = _mirror_flux(), left = _mirror_side(), right = _mirror_side());
        fixed = !moving,
    )
    options = moving ? (use_ale = true, slip = (:left => 1, :right => 1)) : (;)
    return setup(problem; energy_state = energy, tensor = _FULL_K, options...)
end

# States of a set-up deck: its start, a mixed reacting profile whose
# temperature varies in every direction, a hot state, negative masses and
# temperatures, and every unknown perturbed (the node positions by a twentieth
# of a cell).
function _mirror_states(cp)
    layout = cp.def.layout
    u0 = cp.u0
    n = n_cells(layout)
    s = cp.def.setup
    V = s.reference.volume
    cell(T, ξ) = begin
        u = copy(u0)
        for i = 1:n
            m = Tuple(ξ(i) .* V[i])
            for j in eachindex(m)
                u[mass_index(layout, i, j)] = m[j]
            end
            u[energy_index(layout, i)] =
                energy_state_value(energy_state(layout), s, T(i), m, i)
        end
        u
    end
    perturbed = u0 .* (1 .+ 0.2 .* sin.(1:length(u0)))
    if is_moving(layout)
        h = minimum(s.reference.thickness)
        for nd = 1:n_nodes(layout), k = 1:2
            r = position_index(layout, nd, k)
            perturbed[r] = u0[r] + 0.05h * sin(r)
        end
    end
    return (;
        start = copy(u0),
        mixed = cell(
            i -> 450.0 + 300.0 * i / n + 40.0 * sin(1.7i),
            i -> (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n, 0.3),
        ),
        hot = cell(i -> 950.0, i -> (300.0, 40.0, 1.0)),
        negative = cell(i -> -300.0 - i, i -> (-450.0, -15.0i, -0.5)),
        perturbed,
    )
end

# A half-domain state as a full-domain state: each cell's unknowns at its
# direct and its mirror image (`cells`, the planar deck's by default), each
# node's position at its direct image and, its first coordinate reversed, at
# its mirror image.
function _lift_mirrored(uh, half, full; cells = _CELL_IMAGES)
    Lh, Lf = half.def.layout, full.def.layout
    u = zeros(state_length(Lf))
    for (i, images) in enumerate(cells), c in images
        for j = 1:n_components(Lh)
            u[mass_index(Lf, c, j)] = uh[mass_index(Lh, i, j)]
        end
        u[energy_index(Lf, c)] = uh[energy_index(Lh, i)]
        is_moving(Lf) && (u[multiplier_index(Lf, c)] = uh[multiplier_index(Lh, i)])
    end
    if is_moving(Lf)
        for (nd, (direct, mirror)) in enumerate(_NODE_IMAGES), k = 1:2
            u[position_index(Lf, mirror, k)] =
                (k == 1 ? -1 : 1) * uh[position_index(Lh, nd, k)]
            u[position_index(Lf, direct, k)] = uh[position_index(Lh, nd, k)]
        end
    end
    return u
end

# The residual of a set-up deck at `u`.
function _rows_at(cp, u; t = 0.3)
    du = zeros(length(u))
    residual!(du, u, cp.def, t, cp.ws)
    return du
end

# The largest difference of `b` from `a` over the largest entry of `a`, or
# over `floor` where that is larger; where both vanish, `b` must be zero.
function _relative_gap(a, b; floor = 0.0)
    s = max(maximum(abs, a), floor)
    s == 0 && return all(iszero, b) ? 0.0 : Inf
    return maximum(abs, a .- b) / s
end

# Per row kind: the half domain's rows `dh`, the full domain's rows `df` at
# their direct images and at their mirror images (`cells`, the planar deck's
# by default); on a moving mesh also the node velocities `wh` and `wf`. A node
# row's first component is reversed at the mirror image.
function _mirror_kinds(dh, df, Lh, Lf; wh = nothing, wf = nothing, cells = _CELL_IMAGES)
    kinds = Pair{Symbol,NTuple{3,Vector{Float64}}}[]
    by_cell(index) = (
        [dh[index(Lh, i)] for i in eachindex(cells)],
        [df[index(Lf, c)] for (c, _) in cells],
        [df[index(Lf, c)] for (_, c) in cells],
    )
    for j = 1:n_components(Lh)
        push!(kinds, Symbol(:mass, j) => by_cell((L, i) -> mass_index(L, i, j)))
    end
    push!(kinds, :energy => by_cell(energy_index))
    is_moving(Lh) || return kinds
    push!(kinds, :multiplier => by_cell(multiplier_index))
    for k = 1:2
        σ = k == 1 ? -1.0 : 1.0
        push!(
            kinds,
            Symbol(:position, k) => (
                [dh[position_index(Lh, nd, k)] for nd in eachindex(_NODE_IMAGES)],
                [df[position_index(Lf, c, k)] for (c, _) in _NODE_IMAGES],
                [σ * df[position_index(Lf, c, k)] for (_, c) in _NODE_IMAGES],
            ),
            Symbol(:velocity, k) => (
                [wh[2*(nd-1)+k] for nd in eachindex(_NODE_IMAGES)],
                [wf[2*(c-1)+k] for (c, _) in _NODE_IMAGES],
                [σ * wf[2*(c-1)+k] for (_, c) in _NODE_IMAGES],
            ),
        )
    end
    return kinds
end

# Per kind, the half domain's rows against the full domain's, and the full
# domain's against their mirror images, at 1e-12 of the kind's scale (the
# multipliers' rows, round-off on both sides at a consistent state, over at
# least `θV`); returns the largest of each.
function _mirror_check(label, kinds; θV = 0.0)
    worst = (0.0, 0.0)
    for (kind, (a, b, c)) in kinds
        floor = kind === :multiplier ? θV : 0.0
        gaps = (_relative_gap(a, b; floor), _relative_gap(b, c; floor))
        all(<=(1e-12), gaps) ||
            @info "$label, $kind: half against full, full against its mirror" gaps
        @test gaps[1] <= 1e-12
        @test gaps[2] <= 1e-12
        worst = max.(worst, gaps)
    end
    return worst
end

# On fixed meshes, at every state of `_mirror_states` but `perturbed`: the
# half domain's rows against the full domain's at the lifted state, per kind,
# the cells' images `cells`; returns the largest gaps.
function _mirrored_rows(half, full; cells = _CELL_IMAGES)
    Lh, Lf = half.def.layout, full.def.layout
    worst = (0.0, 0.0)
    for (name, uh) in pairs(_mirror_states(half))
        name === :perturbed && continue
        @testset "$name" begin
            dh = _rows_at(half, uh)
            df = _rows_at(full, _lift_mirrored(uh, half, full; cells))
            @test all(isfinite, dh)
            @test all(isfinite, df)
            worst =
                max.(worst, _mirror_check("$name", _mirror_kinds(dh, df, Lh, Lf; cells)))
        end
    end
    return worst
end

function _half_against_full_fixed(energy)
    half, full = _half_domain(energy), _full_domain(energy)
    @test findall(find_kernel(ConductionKernel, half.def.kernels).mirror) ==
          sort(boundary_faces(half.def.setup.topology, :left))
    @test find_kernel(ConductionKernel, full.def.kernels).mirror === nothing
    # The meshes are each other's images, exactly.
    xh, xf = half.problem.mesh.positions, full.problem.mesh.positions
    @test all(nd -> xh[nd] == xf[_NODE_IMAGES[nd][1]], eachindex(xh))
    @test all(nd -> xh[nd] == SVector(-1, 1) .* xf[_NODE_IMAGES[nd][2]], eachindex(xh))
    worst = _mirrored_rows(half, full)
    @info "a half domain against the full one, fixed mesh, $(energy) form" half_against_full =
        worst[1] full_against_its_mirror = worst[2]
end

# The negative control: with its plane merely adiabatic the half domain's
# cells on the plane fit their gradients without the mirror datum, and their
# fluxes differ from the full domain's (the temperature varies along the
# plane and the mesh is distorted).
function _half_without_symmetry(energy)
    plain, full = _half_domain(energy; symmetry = ()), _full_domain(energy)
    @test find_kernel(ConductionKernel, plain.def.kernels).mirror === nothing
    states = _mirror_states(plain)
    for name in (:start, :mixed)
        uh = states[name]
        kinds = _mirror_kinds(
            _rows_at(plain, uh),
            _rows_at(full, _lift_mirrored(uh, plain, full)),
            plain.def.layout,
            full.def.layout,
        )
        gap = maximum(_relative_gap(a, b) for (_, (a, b, _)) in kinds)
        @info "the half domain without its symmetry tag against the full one, $(energy) form, $(name)" gap
        @test gap > 1e-6
    end
end

# Under the potential closure the multipliers are set consistent on both
# sides; the node velocities and every row are compared there and at
# multipliers moved off the consistent ones, mirrored, where the multipliers'
# rows are of physical size.
function _half_against_full_moving(energy)
    half, full = _half_domain(energy; moving = true), _full_domain(energy; moving = true)
    Lh, Lf = half.def.layout, full.def.layout
    @test closure_unknowns(Lh) === :multipliers
    @test closure_unknowns(Lf) === :multipliers
    worst = (0.0, 0.0)
    for (name, u) in pairs(_mirror_states(half))
        name === :perturbed && continue
        @testset "$name" begin
            uh = consistent_state!(copy(u), half.def, half.ws, 0.3)
            uf = consistent_state!(_lift_mirrored(uh, half, full), full.def, full.ws, 0.3)
            λ = (
                [uh[multiplier_index(Lh, i)] for i in eachindex(_CELL_IMAGES)],
                [uf[multiplier_index(Lf, c)] for (c, _) in _CELL_IMAGES],
                [uf[multiplier_index(Lf, c)] for (_, c) in _CELL_IMAGES],
            )
            worst = max.(worst, _mirror_check("$name", [:consistent_multipliers => λ]))
            dh = _rows_at(half, uh)
            wh = copy(half.ws.derived.w)
            θV = maximum(abs, half.ws.contributions.θ .* half.ws.derived.V_eval)
            df = _rows_at(full, uf)
            wf = copy(full.ws.derived.w)
            @test all(isfinite, dh)
            @test all(isfinite, df)
            kinds = _mirror_kinds(dh, df, Lh, Lf; wh, wf)
            worst = max.(worst, _mirror_check("$name, consistent", kinds; θV))
            off = copy(uh)
            for i = 1:n_cells(Lh)
                off[multiplier_index(Lh, i)] *= 1 + 0.2 * sin(i)
            end
            dh = _rows_at(half, off)
            wh = copy(half.ws.derived.w)
            df = _rows_at(full, _lift_mirrored(off, half, full))
            wf = copy(full.ws.derived.w)
            @test all(isfinite, dh)
            @test all(isfinite, df)
            kinds = _mirror_kinds(dh, df, Lh, Lf; wh, wf)
            worst =
                max.(worst, _mirror_check("$name, off the consistent multipliers", kinds))
        end
    end
    @info "a half domain against the full one, potential closure, $(energy) form" half_against_full =
        worst[1] full_against_its_mirror = worst[2]
end

@testset "a half domain beside its symmetry plane has the full domain's rows, fixed mesh: $(energy) form" for energy in
                                                                                                              (
    :temperature,
    :enthalpy,
)
    _half_against_full_fixed(energy)
end

@testset "the half domain with its plane merely adiabatic differs from the full domain: $(energy) form" for energy in
                                                                                                            (
    :temperature,
    :enthalpy,
)
    _half_without_symmetry(energy)
end

@testset "a half domain beside its symmetry plane has the full domain's rows, potential closure: $(energy) form" for energy in
                                                                                                                     (
    :temperature,
    :enthalpy,
)
    _half_against_full_moving(energy)
end

# ============================================================================
# Symmetry faces: containment and allocations
# ============================================================================

# The residual finite, the dense Jacobian finite and inside the pattern, and
# the colored Jacobian equal to it per entry, at `u`.
function _contained(cp, u; t = 0.3)
    @test all(isfinite, _rows_at(cp, u; t))
    Jd = dense_jacobian(cp.def, cp.ws, u, t)
    @test all(isfinite, Jd)
    @test isempty(missing_entries(Jd, cp.jacobian.pattern))
    J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, t)
    @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
end

# Trial states of the moving half domain, from smooth nonzero multipliers: a
# face of the symmetry plane collapsed (node (1, 3) on node (1, 4)), and the
# cell (1, 3) beside the plane flattened (its top nodes on its bottom ones,
# which collapses its face on the plane too).
function _plane_trial_states(cp)
    L = cp.def.layout
    base = copy(cp.u0)
    for i = 1:n_cells(L)
        base[multiplier_index(L, i)] = 1e-7 * sin(1.3i)
    end
    node(a, b) = a + (b - 1) * (_MM + 1)
    at(nd) = SVector(cp.u0[position_index(L, nd, 1)], cp.u0[position_index(L, nd, 2)])
    function moved(moves)
        u = copy(base)
        for (nd, x) in moves, k = 1:2
            u[position_index(L, nd, k)] = x[k]
        end
        return u
    end
    return (
        "a collapsed face on the plane" => moved([node(1, 3) => at(node(1, 4))]),
        "a flattened cell on the plane" =>
            moved([node(1, 4) => at(node(1, 3)), node(2, 4) => at(node(2, 3))]),
    )
end

function _symmetric_containment(energy, moving)
    cp = _half_domain(energy; moving)
    for (name, u) in pairs(_mirror_states(cp))
        @testset "$name" begin
            _contained(cp, u)
        end
    end
    moving || return nothing
    for (name, u) in _plane_trial_states(cp)
        @testset "$name" begin
            _contained(cp, u)
        end
    end
    return nothing
end

function _symmetric_allocations(energy, moving)
    r, j = _allocations(_half_domain(energy; moving))
    @test r == 0
    @test j == 0
end

@testset "containment with a symmetry face, $(name): $(energy) form" for (name, moving) in
                                                                         (
        ("fixed mesh", false),
        ("potential closure", true),
    ),
    energy in (:temperature, :enthalpy)

    _symmetric_containment(energy, moving)
end

@testset "no allocations with a symmetry face, $(name): $(energy) form" for (
        name,
        moving,
    ) in (
        ("fixed mesh", false),
        ("potential closure", true),
    ),
    energy in (:temperature, :enthalpy)

    _symmetric_allocations(energy, moving)
end

# ============================================================================
# The axis of a meridian section: the mirror datum
# ============================================================================

# The kernel `k` without its mirror table.
_unmirrored(k::ConductionKernel{A,F,C}) where {A,F,C} =
    ConductionKernel{A,F,C}(k.d_floor, k.tensor, k.contact)

# A 3 × 2 meridian section of a cylinder 1 m in radius and height: the cells
# of its first column on the axis, their centres at r = 0.15 m.
_meridian() = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]; coordinates = Cylindrical())

# The axis is a symmetry line: each axis cell's fit takes the mirror datum,
# `e_r e_rᵀ` with no right-hand side, on top of its neighbours' data; the
# other cells' fits are those of a kernel without the table.
function _axis_datum(energy)
    cp = _symmetric_setup(_meridian(); symmetry = (), energy_state = energy)
    kw = find_kernel(ConductionKernel, cp.def.kernels)
    topo = cp.def.setup.topology
    axis = axis_faces(topo)
    @test length(axis) == 2
    @test kw.mirror isa Vector{Bool}
    @test findall(kw.mirror) == sort(axis)
    k0 = _unmirrored(kw)
    @test k0.mirror === nothing
    _residual(cp)
    ds = cp.ws.derived
    g = ds.geometry
    @test all(f -> g.face_normal[f] == SVector(-1.0, 0.0), axis)
    on = [topo.faces[f].cells[1] for f in axis]
    e_r = SVector(1.0, 0.0)
    for i = 1:n_cells(topo)
        M1, b1 = _normal_equations(kw, ds, topo, i, Float64)
        M0, b0 = _normal_equations(k0, ds, topo, i, Float64)
        @test b1 == b0
        @test M1 == (i in on ? M0 + e_r * e_r' : M0)
    end
end

@testset "the mirror datum at the axis: e_r e_rᵀ in an axis cell's normal matrix, $(energy) form" for energy in
                                                                                                      (
    :temperature,
    :enthalpy,
)
    _axis_datum(energy)
end

# The mirror image of an axis cell has the cell's own tensor only where the
# radial direction is a principal one: `K_rz ≠ 0` in an axis cell is refused,
# `diag(4, 1)` there accepted, a turned tensor off the axis too.
function _axis_tensors(energy)
    rz = _meridian()
    aligned = SMatrix{2,2}(Diagonal(SVector(4.0, 1.0)))
    turned = _tensor(π / 6)
    @test turned[1, 2] != 0
    caught = @test_throws ArgumentError _symmetric_setup(
        rz;
        symmetry = (),
        energy_state = energy,
        tensor = x -> x[1] < 0.3 ? turned : aligned,
    )
    message = sprint(showerror, caught.value)
    @test occursin("principal direction", message)
    @test occursin(":axis", message)
    for tensor in (aligned, x -> x[1] < 0.3 ? aligned : turned)
        cp = _symmetric_setup(rz; symmetry = (), energy_state = energy, tensor)
        @test find_kernel(ConductionKernel, cp.def.kernels).mirror isa Vector{Bool}
    end
end

@testset "axis cells refuse a tensor whose radial direction is not principal, $(energy) form" for energy in
                                                                                                  (
    :temperature,
    :enthalpy,
)
    _axis_tensors(energy)
end

# ============================================================================
# The meridian section: a half domain against the full one
# ============================================================================

# The full meridian section [0, R] × [−H/2, H/2] of n_r × 2n_h cells and its
# half z < 0 of n_r × n_h cells, both moved by a displacement whose radial
# component vanishes on the axis and is even in z, and whose axial component
# vanishes on the mid-plane z = 0 and is odd in z: the full mesh is its own
# mirror image across the mid-plane, the axis stays at r = 0 and the
# mid-plane a straight line of nodes.
const _RR, _RH, _RNR, _RNH = 0.01, 0.01, 4, 3
const _RADII = collect(range(0.0, _RR; length = _RNR + 1))
const _HALF_Z = collect(range(-_RH / 2, 0.0; length = _RNH + 1))
const _FULL_Z = [_HALF_Z; -reverse(_HALF_Z[1:(end-1)])]
_meridian_mirrored(x) = SVector(
    x[1] + 0.15 * _RR / _RNR * sin(π * x[1] / _RR) * cos(π * x[2] / _RH),
    x[2] + 0.15 * _RH / (2 * _RNH) * sin(2π * x[2] / _RH) * sin(π * x[1] / _RR + 0.3),
)

# Half-section cell (a, b) is the full section's cell (a, b), its mirror
# image the cell (a, 2n_h + 1 − b); half-section node (a, b) is the full
# section's node (a, b), its mirror image the node (a, 2n_h + 2 − b), so that
# a node on the mid-plane is its own image.
const _RZ_CELL_IMAGES =
    [(a + (b - 1) * _RNR, a + (2 * _RNH - b) * _RNR) for b = 1:_RNH for a = 1:_RNR]
const _RZ_NODE_IMAGES = [
    (a + (b - 1) * (_RNR + 1), a + (2 * _RNH + 1 - b) * (_RNR + 1)) for b = 1:(_RNH+1)
    for a = 1:(_RNR+1)
]

# diag(4, 1) in the axis column and in the rows of cells on either side of
# the mid-plane, where the axis's and the plane's normals are then principal
# directions; elsewhere diag(4, 1) turned by −30° below the mid-plane and by
# 30° above it, the mirror images of each other.
const _RZ_HALF_K =
    [_sym(_tensor(a == 1 || b == _RNH ? 0.0 : -π / 6)) for b = 1:_RNH for a = 1:_RNR]
const _RZ_FULL_K = [
    _sym(_tensor(a == 1 || b in (_RNH, _RNH + 1) ? 0.0 : b > _RNH ? π / 6 : -π / 6)) for
    b = 1:(2*_RNH) for a = 1:_RNR
]

# The ends under a flux that varies with r and not with z; the outer side
# convective (`_mirror_side`).
_meridian_flux() =
    RadiativeFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.3 * (x[1] / _RR)^2))) +
    RadiativeBC(T_inf = 300.0)

# A fixed deck of the charring solid on the nodes `_RADII` × `zs` under the
# conditions `thermal`, its temperature even in z.
_meridian_problem(zs, thermal; symmetry = ()) = PyrolysisProblem(
    mesh = box_mesh(
        _RADII,
        zs;
        transform = _meridian_mirrored,
        coordinates = Cylindrical(),
        fixed = true,
    ),
    material = _charring(),
    bc_set = BoundaryConditionSet(; thermal, symmetry),
    T_initial = x -> 600.0 + 3e6 * x[2]^2 + 2e4 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
)

# The half section with its mid-plane :top a symmetry tag (with `symmetry =
# ()` adiabatic), and the full section.
_meridian_half(energy; symmetry = (:top,)) = setup(
    _meridian_problem(
        _HALF_Z,
        (bottom = _meridian_flux(), right = _mirror_side());
        symmetry,
    );
    energy_state = energy,
    tensor = _RZ_HALF_K,
)
_meridian_full(energy) = setup(
    _meridian_problem(
        _FULL_Z,
        (bottom = _meridian_flux(), top = _meridian_flux(), right = _mirror_side()),
    );
    energy_state = energy,
    tensor = _RZ_FULL_K,
)

function _meridian_half_against_full(energy)
    half, full = _meridian_half(energy), _meridian_full(energy)
    th, tf = half.def.setup.topology, full.def.setup.topology
    # The half's mid-plane and both sections' axes take the mirror datum.
    @test length(axis_faces(th)) == _RNH
    @test length(axis_faces(tf)) == 2 * _RNH
    @test findall(find_kernel(ConductionKernel, half.def.kernels).mirror) ==
          sort([boundary_faces(th, :top); axis_faces(th)])
    @test findall(find_kernel(ConductionKernel, full.def.kernels).mirror) ==
          sort(axis_faces(tf))
    # The meshes are each other's images, exactly; the axis lies at r = 0.
    xh, xf = half.problem.mesh.positions, full.problem.mesh.positions
    @test all(nd -> xh[nd] == xf[_RZ_NODE_IMAGES[nd][1]], eachindex(xh))
    @test all(nd -> xh[nd] == SVector(1, -1) .* xf[_RZ_NODE_IMAGES[nd][2]], eachindex(xh))
    @test all(nd -> xf[nd][1] == 0, 1:(_RNR+1):length(xf))
    worst = _mirrored_rows(half, full; cells = _RZ_CELL_IMAGES)
    @info "a half meridian section against the full one, $(energy) form" half_against_full =
        worst[1] full_against_its_mirror = worst[2]
end

# The negative control: with its mid-plane merely adiabatic the half
# section's cells beside the plane fit their gradients without the mirror
# datum, and their fluxes differ from the full section's (the temperature
# varies along the plane and the mesh is distorted). Its axis cells keep
# theirs.
function _meridian_half_without_symmetry(energy)
    plain, full = _meridian_half(energy; symmetry = ()), _meridian_full(energy)
    topo = plain.def.setup.topology
    @test findall(find_kernel(ConductionKernel, plain.def.kernels).mirror) ==
          sort(axis_faces(topo))
    states = _mirror_states(plain)
    for name in (:start, :mixed)
        uh = states[name]
        kinds = _mirror_kinds(
            _rows_at(plain, uh),
            _rows_at(full, _lift_mirrored(uh, plain, full; cells = _RZ_CELL_IMAGES)),
            plain.def.layout,
            full.def.layout;
            cells = _RZ_CELL_IMAGES,
        )
        gap = maximum(_relative_gap(a, b) for (_, (a, b, _)) in kinds)
        @info "the half meridian section without its symmetry tag against the full one, $(energy) form, $(name)" gap
        @test gap > 1e-6
    end
end

@testset "a half meridian section beside its symmetry plane has the full section's rows: $(energy) form" for energy in
                                                                                                             (
    :temperature,
    :enthalpy,
)
    _meridian_half_against_full(energy)
end

@testset "the half meridian section with its plane merely adiabatic differs from the full section: $(energy) form" for energy in
                                                                                                                       (
    :temperature,
    :enthalpy,
)
    _meridian_half_without_symmetry(energy)
end

# ============================================================================
# The meridian section: linear fields
# ============================================================================

# The unit square of a meridian section waved, the axis kept at r = 0; its
# first column of cells on the axis.
_waved_meridian() = box_mesh(
    0:0.2:1.0,
    0:0.25:1.0;
    transform = _wave,
    coordinates = Cylindrical(),
    fixed = true,
)

# The field T = 600 + b·x under the uniform tensor `A` (k = 2) on the waved
# meridian section, set up in the form `energy` (the axis cells take the
# mirror datum): the largest error of the interior faces' conducted flux per
# unit area against the exact −n·(k A b), over the largest exact one, at the
# faces whose cells `pair(o, nb)` selects; the largest error of the gradient
# against `b` over |b| in the cells `cell(i)` selects, and in the others.
function _meridian_linear_errors(A, b, energy; pair = (o, nb) -> true, cell = i -> true)
    cp = _interface_setup(
        _waved_meridian(),
        A;
        k = 2.0,
        T = x -> 600.0 + dot(b, x),
        thermal = (;),
        energy,
    )
    _, c = _residual(cp)
    topo = cp.def.setup.topology
    g = cp.ws.derived.geometry
    flux, scale = 0.0, 0.0
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        nb == 0 && continue
        exact = -dot(g.face_normal[f], 2.0 * A * b)
        scale = max(scale, abs(exact))
        pair(o, nb) && (flux = max(flux, abs(c.F_energy[f] - exact)))
    end
    selected, others = 0.0, 0.0
    for i = 1:n_cells(topo)
        e = norm(cell_gradient(c, Val(2), i) - b) / norm(b)
        cell(i) ? (selected = max(selected, e)) : (others = max(others, e))
    end
    return (; flux = flux / scale, gradient = selected, others)
end

# The axis column of the waved meridian section: the cells with a face on the
# axis.
function _axis_column()
    topo = _waved_meridian().topology
    return Set(topo.faces[f].cells[1] for f in axis_faces(topo))
end

# A field linear in z alone is even in r, so the axis datum ∂T/∂r = 0 agrees
# with it: every gradient and every interior face's flux is exact. A field
# that also varies with r is not even: the axis cells' fits are not exact (the
# datum enters them), and every face between two cells off the axis column
# still is.
function _meridian_linear(A, energy)
    e = _meridian_linear_errors(A, SVector(0.0, -200.0), energy)
    @test e.flux < 1e-12
    @test e.gradient < 1e-12
    axis = _axis_column()
    @test length(axis) == 4
    off = i -> !(i in axis)
    e = _meridian_linear_errors(
        A,
        SVector(300.0, -200.0),
        energy;
        pair = (o, nb) -> off(o) && off(nb),
        cell = off,
    )
    @test e.flux < 1e-12
    @test e.gradient < 1e-12
    @test e.others > 1e-6
end

@testset "linear fields on a waved meridian section with axis cells: exact fluxes under $(name), $(energy) form" for (
        name,
        A,
    ) in (
        ("the identity", SMatrix{2,2}(1.0I)),
        ("diag(4, 1)", SMatrix{2,2}(Diagonal(SVector(4.0, 1.0)))),
    ),
    energy in (:temperature, :enthalpy)

    _meridian_linear(A, energy)
end

# ============================================================================
# The meridian section: a steady manufactured solution
# ============================================================================

# T = 300 + 100 cos(πr/2) sin(πz) on the meridian section [0, 1]² of a
# cylinder, even in r and 300 K on its outer side and its ends, under the
# conductivity k A, A = diag(A_rr, A_zz), with the planar manufactured
# solution's ρ, c and k: the source
# −[(1/r) ∂_r(r k A_rr ∂_r T) + ∂_z(k A_zz ∂_z T)] / (ρc), at the cell
# centres, makes it steady. The mesh is the square moved by the planar
# solution's distortion, which keeps the axis at r = 0.
_meridian_mms_T(x) = 300.0 + 100.0 * cos(π * x[1] / 2) * sin(π * x[2])
function _meridian_mms_source(A)
    return (x, t) -> begin
        a, b = π / 2, π
        S, C = sin(b * x[2]), cos(a * x[1])
        # sin(a r)/r, a on the axis
        sr = x[1] == 0 ? a : sin(a * x[1]) / x[1]
        div = -100 * (A[1, 1] * a * (sr + a * C) * S + A[2, 2] * b^2 * C * S)
        return -PLANAR_MMS_k * div / (PLANAR_MMS_ρ * PLANAR_MMS_c)
    end
end

# The cell-temperature L² (over the revolved volume) and L∞ errors of the
# steady state on n × n cells, held at 300 K on every face but the axis's,
# in the form `energy`.
function _meridian_mms_error(n, A, energy)
    s = SolidComponent(:s, ρ = PLANAR_MMS_ρ, c = PLANAR_MMS_c, k = PLANAR_MMS_k)
    held = DirichletThermalBC(300.0)
    problem = PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 1.0; length = n + 1),
            range(0.0, 1.0; length = n + 1);
            transform = planar_mms_square,
            coordinates = Cylindrical(),
            fixed = true,
        ),
        material = Material(name = :conductor, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(thermal = (right = held, bottom = held, top = held)),
        T_initial = x -> 300.0,
        ξ_initial = [x -> PLANAR_MMS_ρ],
        tspan = (0.0, 1.0),
    )
    cp = setup(
        problem;
        energy_state = energy,
        tensor = A,
        sources = VolumetricSources(nothing, _meridian_mms_source(A)),
    )
    layout = cp.def.layout
    rows = [energy_index(layout, i) for i = 1:n_cells(layout)]
    u = copy(cp.u0)
    du = zeros(length(u))
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 0.0, cp.ws)
    scale = maximum(abs, du[rows])
    for _ = 1:2
        residual!(du, u, cp.def, 0.0, cp.ws)
        jacobian!(J, cp.jacobian, u, 0.0)
        u[rows] .-= J[rows, rows] \ du[rows]
    end
    residual!(du, u, cp.def, 0.0, cp.ws)
    @test maximum(abs, du[rows]) <= 1e-10 * scale
    ds = cp.ws.derived
    g = ds.geometry
    e = [ds.T[i] - _meridian_mms_T(g.cell_center[i]) for i = 1:n_cells(layout)]
    return sqrt(sum(e .^ 2 .* g.cell_volume) / sum(g.cell_volume)), maximum(abs, e)
end

function _meridian_mms(name, A, energy)
    sizes = (8, 16, 32, 64)
    errors = [_meridian_mms_error(n, A, energy) for n in sizes]
    l2, linf = first.(errors), last.(errors)
    l2_orders = log2.(l2[1:(end-1)] ./ l2[2:end])
    linf_orders = log2.(linf[1:(end-1)] ./ linf[2:end])
    @info "steady manufactured solution on a meridian section under $(name), $(energy) form, $(join(sizes, ", ")) cells a side" l2 =
        join(l2, ", ") linf = join(linf, ", ") l2_orders = join(l2_orders, ", ") linf_orders =
        join(linf_orders, ", ")
    @test all(>=(1.9), l2_orders)
    @test all(>=(1.9), linf_orders)
end

@testset "a steady manufactured solution even in r on a distorted meridian section with axis cells: second order under $(name), $(energy) form" for (
        name,
        A,
    ) in (
        ("the identity", SMatrix{2,2}(1.0I)),
        ("diag(4, 1)", SMatrix{2,2}(Diagonal(SVector(4.0, 1.0)))),
    ),
    energy in (:temperature, :enthalpy)

    _meridian_mms(name, A, energy)
end

# ============================================================================
# The meridian section: containment and allocations
# ============================================================================

# The full meridian section of the half-domain comparison: axis cells, a
# tensor aligned in the axis column and turned elsewhere, the charring solid.
function _meridian_containment(energy)
    cp = _meridian_full(energy)
    for (name, u) in pairs(_mirror_states(cp))
        @testset "$name" begin
            _contained(cp, u)
        end
    end
end

function _meridian_allocations(energy)
    r, j = _allocations(_meridian_full(energy))
    @test r == 0
    @test j == 0
end

@testset "containment on a meridian section with axis cells and a tensor: $(energy) form" for energy in
                                                                                              (
    :temperature,
    :enthalpy,
)
    _meridian_containment(energy)
end

@testset "no allocations on a meridian section with axis cells and a tensor: $(energy) form" for energy in
                                                                                                 (
    :temperature,
    :enthalpy,
)
    _meridian_allocations(energy)
end

# ============================================================================
# The annulus: a steady manufactured solution
# ============================================================================

# T = 300 + 100 sin(πs)(1 + ½ cos 2θ), s = (r − r_i)/L, L = r_o − r_i, on the
# planar annulus r_i = 0.2 ≤ r ≤ r_o = 1, under the conductivity k K with
# K = a_r r̂r̂ᵀ + a_t θ̂θ̂ᵀ, a_r and a_t constant (both 1: the identity). In polar
# coordinates ∇T = T_r r̂ + (T_θ/r) θ̂ and ∇·(q_r r̂ + q_θ θ̂) =
# (1/r) ∂_r(r q_r) + (1/r) ∂_θ q_θ, so
#   ∇·(k K∇T) = k [a_r (T_rr + T_r/r) + a_t T_θθ/r²],
# with g = 1 + ½ cos 2θ
#   T_r = 100 (π/L) cos(πs) g,  T_rr = −100 (π/L)² sin(πs) g,
#   T_θθ = −200 sin(πs) cos 2θ.
# The source −∇·(k K∇T)/(ρc), at the cell centres, makes it steady; ρ, c and
# k are the planar manufactured solution's.
const _ANNULUS_RI, _ANNULUS_RO = 0.2, 1.0
_angle(x) = atan(x[2], x[1])
_annulus_s(x) = (norm(x) - _ANNULUS_RI) / (_ANNULUS_RO - _ANNULUS_RI)
_annulus_mms_T(x) = 300.0 + 100.0 * sinpi(_annulus_s(x)) * (1 + 0.5 * cos(2 * _angle(x)))
function _annulus_mms_source(a_r, a_t)
    return (x, t) -> begin
        r, θ, s = norm(x), _angle(x), _annulus_s(x)
        L = _ANNULUS_RO - _ANNULUS_RI
        g = 1 + 0.5 * cos(2θ)
        T_r = 100 * (π / L) * cospi(s) * g
        T_rr = -100 * (π / L)^2 * sinpi(s) * g
        T_θθ = -200 * sinpi(s) * cos(2θ)
        div = a_r * (T_rr + T_r / r) + a_t * T_θθ / r^2
        return -PLANAR_MMS_k * div / (PLANAR_MMS_ρ * PLANAR_MMS_c)
    end
end

# The ring-orthotropic tensor a_r r̂r̂ᵀ + a_t θ̂θ̂ᵀ at the angle of `x`,
# symmetrised.
function _ring_tensor(x, a_r, a_t)
    e_r = normalize(x)
    e_θ = SVector(-e_r[2], e_r[1])
    return _sym(a_r * e_r * e_r' + a_t * e_θ * e_θ')
end

# The cell-temperature L² and L∞ errors of the steady state on the annulus of
# n × 6n cells, the exact field held at the face centres of both circles (a
# chord's centre lies inside its circle), in the form `energy`; the identity
# where a_r = a_t, else the ring tensor at each cell's centroid.
function _annulus_mms_error(n, a_r, a_t, energy)
    s = SolidComponent(:s, ρ = PLANAR_MMS_ρ, c = PLANAR_MMS_c, k = PLANAR_MMS_k)
    held = DirichletThermalBC(AtFace((x, t) -> _annulus_mms_T(x)))
    problem = PyrolysisProblem(
        mesh = annulus_mesh(
            range(_ANNULUS_RI, _ANNULUS_RO; length = n + 1),
            6n;
            fixed = true,
        ),
        material = Material(name = :conductor, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(thermal = (inner = held, outer = held)),
        T_initial = x -> 300.0,
        ξ_initial = [x -> PLANAR_MMS_ρ],
        tspan = (0.0, 1.0),
    )
    cp = setup(
        problem;
        energy_state = energy,
        tensor = a_r == a_t ? nothing : x -> _ring_tensor(x, a_r, a_t),
        sources = VolumetricSources(nothing, _annulus_mms_source(a_r, a_t)),
    )
    layout = cp.def.layout
    rows = [energy_index(layout, i) for i = 1:n_cells(layout)]
    u = copy(cp.u0)
    du = zeros(length(u))
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 0.0, cp.ws)
    scale = maximum(abs, du[rows])
    for _ = 1:2
        residual!(du, u, cp.def, 0.0, cp.ws)
        jacobian!(J, cp.jacobian, u, 0.0)
        u[rows] .-= J[rows, rows] \ du[rows]
    end
    residual!(du, u, cp.def, 0.0, cp.ws)
    @test maximum(abs, du[rows]) <= 1e-10 * scale
    ds = cp.ws.derived
    g = ds.geometry
    e = [ds.T[i] - _annulus_mms_T(g.cell_center[i]) for i = 1:n_cells(layout)]
    return sqrt(sum(e .^ 2 .* g.cell_volume) / sum(g.cell_volume)), maximum(abs, e)
end

function _annulus_mms(name, a_r, a_t, energy)
    sizes = (8, 16, 32, 64)
    errors = [_annulus_mms_error(n, a_r, a_t, energy) for n in sizes]
    l2, linf = first.(errors), last.(errors)
    l2_orders = log2.(l2[1:(end-1)] ./ l2[2:end])
    linf_orders = log2.(linf[1:(end-1)] ./ linf[2:end])
    @info "steady manufactured solution on an annulus under $(name), $(energy) form, $(join(sizes, ", ")) cells radially" l2 =
        join(l2, ", ") linf = join(linf, ", ") l2_orders = join(l2_orders, ", ") linf_orders =
        join(linf_orders, ", ")
    @test all(o -> 1.9 <= o <= 2.1, l2_orders)
    @test all(o -> 1.9 <= o <= 2.1, linf_orders)
end

@testset "a steady manufactured solution on an annulus: second order under $(name), $(energy) form" for (
        name,
        a_r,
        a_t,
    ) in (
        ("an isotropic conductivity", 1.0, 1.0),
        ("a ring-orthotropic tensor, k_r/k_t = 10", 10.0, 1.0),
    ),
    energy in (:temperature, :enthalpy)

    _annulus_mms(name, a_r, a_t, energy)
end

# ============================================================================
# The annulus: a 60° sector against the full ring
# ============================================================================

# A 60° sector of 5 × 5 cells on the radii 4 to 12 mm, its rays :start and
# :stop symmetry tags, and the full annulus of 5 × 30 cells on the same radii.
# The symmetry group of the hexagon takes the sector onto each sixth
# k = 0, …, 5 of the annulus: the rotation by k·60° for even k, the
# reflection across the ray at (k + 1)·30° for odd k (sixth 1 is the sector's
# mirror image across :stop).
const _POLAR_R = collect(range(0.004, 0.012; length = 6))
const _PNR, _PNS = 5, 5
function _dihedral(k)
    iseven(k) && return _rot(k * π / 3)
    α = (k + 1) * π / 6
    return @SMatrix [cos(2α) sin(2α); sin(2α) -cos(2α)]
end

# Sector cell (i, j) under the k-th element: the annulus cell (i, 5k + j) for
# even k and (i, 5k + 6 − j) for odd k, so the annulus cell (i, j) for k = 0.
_image_cell(i, j, k) = i + (k * _PNS + (iseven(k) ? j : _PNS + 1 - j) - 1) * _PNR

# Each sector cell's six images, the k-th at entry k + 1.
const _SECTOR_IMAGES =
    [ntuple(m -> _image_cell(i, j, m - 1), 6) for j = 1:_PNS for i = 1:_PNR]

# diag(4, 1) along (r, θ) at the angle of each sector cell's centroid, and at
# the ray's angle in the cells beside :start and :stop, whose normals are then
# principal directions; on the annulus each sector cell's tensor carried to
# its images by the same group element. Both symmetrised.
_sector_angle(j) = j == 1 ? 0.0 : j == _PNS ? π / 3 : (j - 0.5) * π / (3 * _PNS)
const _SECTOR_K = [_sym(_tensor(_sector_angle(j))) for j = 1:_PNS for i = 1:_PNR]
const _ANNULUS_K = let K = Vector{SMatrix{2,2,Float64,4}}(undef, 6 * _PNS * _PNR)
    for (c, images) in enumerate(_SECTOR_IMAGES), k = 0:5
        G = _dihedral(k)
        K[images[k+1]] = _sym(G * _SECTOR_K[c] * G')
    end
    K
end

# The charring solid, its outer circle under a flux with six-fold symmetry in
# θ, its inner circle convective (`_mirror_side`), its temperature radial.
_polar_problem(mesh; symmetry = ()) = PyrolysisProblem(
    mesh = mesh,
    material = _charring(),
    bc_set = BoundaryConditionSet(;
        thermal = (
            outer = RadiativeFluxBC(
                AtFace((x, t) -> 5e4 * (1 + 0.3 * cos(6 * _angle(x)))),
            ) + RadiativeBC(T_inf = 300.0),
            inner = _mirror_side(),
        ),
        symmetry,
    ),
    T_initial = x -> 600.0 + 2e4 * norm(x),
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
)

# The sector with its rays symmetry tags (with `symmetry = ()` adiabatic), and
# the full annulus.
_polar_sector(energy; symmetry = (:start, :stop)) = setup(
    _polar_problem(
        sector_mesh(_POLAR_R, range(0.0, π / 3; length = _PNS + 1); fixed = true);
        symmetry,
    );
    energy_state = energy,
    tensor = _SECTOR_K,
)
_polar_annulus(energy) = setup(
    _polar_problem(annulus_mesh(_POLAR_R, 6 * _PNS; fixed = true));
    energy_state = energy,
    tensor = _ANNULUS_K,
)

# At the sector's states lifted to every sixth of the annulus, per kind: the
# sector's rows against the annulus's in the sector's cells, and the annulus's
# rows there against their images under each of the other five elements. The
# rays' normals are oblique to the axes (the :stop ray at 60°).
function _sector_against_annulus(energy)
    sector, annulus = _polar_sector(energy), _polar_annulus(energy)
    ts = sector.def.setup.topology
    @test findall(find_kernel(ConductionKernel, sector.def.kernels).mirror) ==
          sort([boundary_faces(ts, :start); boundary_faces(ts, :stop)])
    @test find_kernel(ConductionKernel, annulus.def.kernels).mirror === nothing
    @test sort(reduce(vcat, collect.(_SECTOR_IMAGES))) == 1:n_cells(annulus.def.layout)
    Ls, La = sector.def.layout, annulus.def.layout
    worst = (0.0, 0.0)
    for (name, us) in pairs(_mirror_states(sector))
        name === :perturbed && continue
        @testset "$name" begin
            d_sector = _rows_at(sector, us)
            d_annulus = _rows_at(
                annulus,
                _lift_mirrored(us, sector, annulus; cells = _SECTOR_IMAGES),
            )
            @test all(isfinite, d_sector)
            @test all(isfinite, d_annulus)
            for m = 2:6
                cells = [(c[1], c[m]) for c in _SECTOR_IMAGES]
                kinds = _mirror_kinds(d_sector, d_annulus, Ls, La; cells)
                worst = max.(worst, _mirror_check("$name, image $(m - 1)", kinds))
            end
        end
    end
    @info "a 60° sector against the annulus, $(energy) form" sector_against_annulus =
        worst[1] annulus_against_its_images = worst[2]
end

# The negative control: with its rays merely adiabatic the sector's cells
# beside them fit their gradients without the mirror datum, and their rows
# differ from the annulus's.
function _sector_without_symmetry(energy)
    plain, annulus = _polar_sector(energy; symmetry = ()), _polar_annulus(energy)
    @test find_kernel(ConductionKernel, plain.def.kernels).mirror === nothing
    states = _mirror_states(plain)
    cells = [(c[1], c[2]) for c in _SECTOR_IMAGES]
    for name in (:start, :mixed)
        us = states[name]
        kinds = _mirror_kinds(
            _rows_at(plain, us),
            _rows_at(annulus, _lift_mirrored(us, plain, annulus; cells = _SECTOR_IMAGES)),
            plain.def.layout,
            annulus.def.layout;
            cells,
        )
        gap = maximum(_relative_gap(a, b) for (_, (a, b, _)) in kinds)
        @info "the sector without its symmetry tags against the annulus, $(energy) form, $(name)" gap
        @test gap > 1e-6
    end
end

@testset "a 60° sector between symmetry rays has the full annulus's rows: $(energy) form" for energy in
                                                                                              (
    :temperature,
    :enthalpy,
)
    _sector_against_annulus(energy)
end

@testset "the sector with its rays merely adiabatic differs from the annulus: $(energy) form" for energy in
                                                                                                  (
    :temperature,
    :enthalpy,
)
    _sector_without_symmetry(energy)
end

# ============================================================================
# The annulus: containment
# ============================================================================

# The annulus of the sector comparison: periodic in θ, a turned tensor in
# every cell, the charring solid.
function _annulus_containment(energy)
    cp = _polar_annulus(energy)
    for (name, u) in pairs(_mirror_states(cp))
        @testset "$name" begin
            _contained(cp, u)
        end
    end
end

@testset "containment on an annulus with a turned tensor in every cell: $(energy) form" for energy in
                                                                                            (
    :temperature,
    :enthalpy,
)
    _annulus_containment(energy)
end

# The full meridian section of the half-domain comparison, moving, from the
# axis: the charring solid under the potential closure with its ends slip
# walls in z (the axis nodes' radial component held by setup), or a solid of
# conductivity k(T) under a prescribed node velocity, where the relative-flux
# kernel floors its face areas; the tensor turned off the axis column, the
# ends under the flux. One residual and one colored Jacobian allocate nothing.
function _moving_meridian_allocations(closure, energy)
    mesh = box_mesh(
        _RADII,
        _FULL_Z;
        transform = _meridian_mirrored,
        coordinates = Cylindrical(),
        pinned = (),
    )
    thermal = (bottom = _meridian_flux(), top = _meridian_flux(), right = _mirror_side())
    T = x -> 600.0 + 3e6 * x[2]^2 + 2e4 * x[1]
    if closure === :potential
        problem = PyrolysisProblem(
            mesh = mesh,
            material = _charring(),
            bc_set = BoundaryConditionSet(; thermal),
            T_initial = T,
            ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
            tspan = (0.0, 1.0),
        )
        cp = setup(
            problem;
            energy_state = energy,
            tensor = _RZ_FULL_K,
            use_ale = true,
            slip = (:bottom => 2, :top => 2),
        )
        @test cp.def.closure isa Pyrolysis.Closures.PotentialClosure
    else
        w = (x, t) -> SVector(-0.2 * x[1] * (1 + sin(3t)), -0.3 * x[2] * cos(2t))
        cp = _interface_setup(
            mesh,
            _RZ_FULL_K;
            k = _kT,
            T,
            thermal,
            energy,
            use_ale = true,
            correction = PrescribedCorrection(w),
        )
        @test find_kernel(RelativeFluxKernel, cp.def.kernels).area_floor isa Vector{Float64}
    end
    @test _allocations(cp) == (0, 0)
end

@testset "no allocations on a moving meridian section from the axis under $(name): $(energy) form" for (
        name,
        closure,
    ) in (
        ("the potential closure", :potential),
        ("a prescribed velocity", :prescribed),
    ),
    energy in (:temperature, :enthalpy)

    _moving_meridian_allocations(closure, energy)
end
