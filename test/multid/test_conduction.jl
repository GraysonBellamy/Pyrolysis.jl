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

# The frame turned by `θ` in the plane of the mesh, about the unresolved
# direction: its columns (cos θ, sin θ, 0), (−sin θ, cos θ, 0) and (0, 0, 1).
_turned(θ) = @SMatrix [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]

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

# The hexahedra of `_bent`, every node pinned.
function _pinned_bent()
    m = _bent()
    return cell_mesh(
        m.positions,
        [m.topology.cells[i].nodes for i = 1:n_cells(m.topology)];
        tag = (i, k, s) -> ((:left, :right), (:front, :back), (:bottom, :top))[k][s+1],
        fixed = true,
    )
end

# Solids of the conductivities `k` (one per solid, each a number or a
# `PerAxis`) at uniform density on `mesh`, each cell holding only the solid
# `solid(center)`, at the cell temperatures `T(center)`, assembled by hand as
# `setup` assembles them: the derived state on the material along its first
# axis; under `orientation` (on a mesh built `fixed = true`) the table of the
# frames' in-plane rows at the face centres of the reference geometry beside
# the material along each axis, the conduction kernel holding it after one
# pass into a buffer with the rows of the conductivities along the axes, and
# the thermal boundary kernel, adiabatic on every tag, sharing it; with no
# orientation, the isotropic kernels. A cell's conductivities are its solid's,
# mixed by the material's rule from its composition. `validate = false`
# admits a solid that does not conduct.
function _composed_conduction(
    mesh,
    T,
    orientation,
    k::Tuple;
    solid = x -> 1,
    validate = true,
)
    NC = length(k)
    given = Material(
        name = :solid,
        components = ntuple(
            j -> SolidComponent(
                Symbol(:s, j),
                ρ = 1000.0,
                c = 1000.0,
                k = k[j],
                validate_properties = validate,
            ),
            NC,
        ),
        reactions = (),
    )
    material = along_axis(given, 1)
    topo = mesh.topology
    D = length(first(mesh.positions))
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, reduce(vcat, mesh.positions), 1.0, topo)
    n = n_cells(topo)
    m0 = [
        solid(g0.cell_center[i]) == j ? 1000.0 * g0.cell_volume[i] : 0.0 for
        j = 1:NC, i = 1:n
    ]
    reference = CellReference(mesh, m0, material; reltol = 1e-6, threshold = 1e-2)
    state_setup = StateSetup(topo, material, reference, nothing)
    layout = StateLayout(NC, topo, TemperatureState())
    T0 = [T(g0.cell_center[i]) for i = 1:n]
    ds = DerivedState{Float64}(layout, state_setup, copy(T0))
    u = zeros(state_length(layout))
    for i = 1:n
        for j = 1:NC
            u[mass_index(layout, i, j)] = m0[j, i]
        end
        u[energy_index(layout, i)] = T0[i]
    end
    derive!(ds, u, layout, state_setup)
    in_plane(f) = SMatrix{D,3,Float64,3 * D}(
        Pyrolysis.Problem.material_frame(orientation, g0.face_center[f])[SOneTo(D), :],
    )
    table =
        orientation === nothing ? nothing :
        FaceFrames(
            [in_plane(f) for f = 1:n_faces(topo)],
            ntuple(a -> along_axis(given, a), 3),
        )
    kernel = with_frames(ConductionKernel(topo, g0), table)
    c = Contributions{Float64}(
        NC,
        0,
        n,
        n_faces(topo),
        n_nodes(topo),
        D;
        axis_rows = table === nothing ? 0 : 3,
    )
    reset!(c)
    contribute!(c, kernel, ds, topo, material, 0.0)
    tags = boundary_tags(topo)
    bc_set = BoundaryConditionSet(
        thermal = NamedTuple{Tuple(tags)}(Tuple(AdiabaticBC() for _ in tags)),
    )
    boundary = ThermalBoundaryKernel(topo, g0, bc_set; frames = table)
    return (; material, topo, ds, c, kernel, boundary, g = ds.geometry)
end

# Interior and boundary fluxes of the linear field T = T₀ + b·x under the
# uniform frame `Q` with the conductivities `k` along its axes, against the
# exact −n·K·b, `K` the in-plane tensor they make, and the cells' gradients
# against b. Every boundary face is taken under the temperature held at the
# field's value there (its surface temperature that value) and under the
# field's flux there (that flux, and the surface temperature recovered).
function _linear_errors(mesh, Q, k::PerAxis, K, b)
    T(x) = 600.0 + dot(b, x)
    r = _composed_conduction(mesh, T, Q, (k,))
    (; topo, ds, c, g) = r
    D = length(b)
    scale = opnorm(Matrix(K)) * norm(b)
    interior, boundary, temperature, gradient = 0.0, 0.0, 0.0, 0.0
    for i = 1:n_cells(topo)
        gradient = max(gradient, norm(cell_gradient(c, Val(D), i) - b))
    end
    for f = 1:n_faces(topo)
        exact = -dot(g.face_normal[f], K * b)
        if topo.faces[f].cells[2] != 0
            interior = max(interior, abs(c.F_energy[f] - exact))
        else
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

@testset "linear fields under frames turned in the plane, conductivities (8, 2, 2): exact fluxes, gradients and surface temperatures on $name" for (
    name,
    mesh,
) in (
    (
        "a sheared quadrilateral mesh",
        box_mesh(0:0.25:1.0, 0:0.2:1.0; transform = _shear, fixed = true),
    ),
    (
        "a distorted quadrilateral mesh",
        box_mesh(0:0.2:1.0, 0:0.25:1.0; transform = _wave, fixed = true),
    ),
)
    b = SVector(300.0, -200.0)
    for θ in (π / 6, π / 2)
        e = _linear_errors(mesh, _turned(θ), PerAxis(8.0, 2.0, 2.0), 2.0 * _tensor(θ), b)
        @info "linear field on $(name) under the frame turned by $(round(Int, rad2deg(θ)))°" e.interior e.boundary e.temperature e.gradient
        @test e.interior < 1e-13
        @test e.boundary < 1e-13
        @test e.temperature < 1e-10
        @test e.gradient < 1e-12
    end
end

@testset "linear fields under turned frames, conductivities (8, 2, 4): exact fluxes, gradients and surface temperatures on $name" for (
    name,
    mesh,
) in (
    (
        "sheared hexahedra",
        box_mesh(0:0.5:1.0, 0:0.5:1.0, 0:0.25:1.0; transform = _shear, fixed = true),
    ),
    ("hexahedra with bent faces", _pinned_bent()),
)
    b = SVector(300.0, -200.0, 150.0)
    for (θ, ϕ) in ((π / 6, π / 5), (π / 2, 0.0))
        e = _linear_errors(
            mesh,
            _rot3(θ, ϕ),
            PerAxis(8.0, 2.0, 4.0),
            2.0 * _tensor3(θ, ϕ),
            b,
        )
        @info "linear field on $(name) under the frame turned by $(round(Int, rad2deg(θ)))° and $(round(Int, rad2deg(ϕ)))°" e.interior e.boundary e.temperature e.gradient
        @test e.interior < 1e-13
        @test e.boundary < 1e-13
        @test e.temperature < 1e-10
        @test e.gradient < 1e-12
    end
end

@testset "under a frame turned by 30°, conductivities (8, 2, 2), the cross part carries what the two-point part misses" begin
    mesh = box_mesh(0:0.25:1.0, 0:0.2:1.0; transform = _shear, fixed = true)
    b = SVector(300.0, -200.0)
    K = 2.0 * _tensor(π / 6)
    r = _composed_conduction(
        mesh,
        x -> 600.0 + dot(b, x),
        _turned(π / 6),
        (PerAxis(8.0, 2.0, 2.0),),
    )
    (; topo, ds, g) = r
    worst = 0.0
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        nb == 0 && continue
        n = g.face_normal[f]
        d_o = center_to_face_distance(g, topo, f, o)
        d_n = center_to_face_distance(g, topo, f, nb)
        two_point = -dot(n, K * n) * (ds.T[nb] - ds.T[o]) / (d_o + d_n)
        worst = max(worst, abs(two_point + dot(n, K * b)) / abs(dot(n, K * b)))
    end
    @info "the two-point part's largest miss" worst
    @test worst > 0.1
end

@testset "a column one cell wide: finite gradients, no cross flux on rectangles" begin
    mesh = box_mesh(0:1.0, 0:0.2:1.0)
    b = SVector(0.0, -200.0)
    r = _composed_conduction(mesh, x -> 600.0 + dot(b, x), nothing, (2.0,))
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
const _A1 = _sym(_tensor3(π / 6, π / 5))

# A field affine on either side of the plane `n·x = c₀`, with the tangential
# gradient `t` and the normal flux `q` common to both sides: continuous in
# temperature and normal flux, the conductivity tensor `K₁` where `n·x < c₀`
# and `K₂` beyond. Returns the field, the gradient on the side of a tensor,
# and the side test.
function _transmission_field(n, c0, K1, K2; t, q = 5.0)
    t = t - dot(t, n) * n
    grad(K) = t + n * ((-q - dot(n, K * t)) / dot(n, K * n))
    first_side(x) = dot(n, x) < c0
    T(x) = 500.0 + dot(t, x) + (dot(n, x) - c0) * dot(n, grad(first_side(x) ? K1 : K2))
    return T, grad, first_side
end

# The largest interior-face flux error and cell-gradient error of the kernel
# on the transmission field across the plane through `origin` with normal `n`
# under `orientation`: on its first side the cells hold a solid of the
# conductivities `k₁` along the axes, which make the tensor `K₁` in the mesh's
# directions, and beyond it one of `k₂`, making `K₂`; relative to the largest
# exact flux and gradient.
function _interface_errors(mesh, n, origin, orientation, (k1, K1), (k2, K2); t)
    T, grad, first_side = _transmission_field(n, dot(n, origin), K1, K2; t)
    r = _composed_conduction(
        mesh,
        T,
        orientation,
        (k1, k2);
        solid = x -> first_side(x) ? 1 : 2,
    )
    (; topo, c, g) = r
    K(i) = first_side(g.cell_center[i]) ? K1 : K2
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

# One frame on both sides of the interface: the conductivities along its axes
# jump by a common factor, or by unequal factors, so that the image correction
# (K₂ − K₁) n leaves the normal; or the grain along the first direction and
# the conductivity along it alone jumping.
@testset "piecewise-affine fields across a planar interface: exact under $(name), shear $(s)" for (
        name,
        orientation,
        side1,
        side2,
    ) in (
        (
            "a frame turned by 27°, conductivities (4, 1, 1) beside 100 times them",
            _turned(27π / 180),
            (PerAxis(4.0, 1.0, 1.0), _Ra),
            (PerAxis(400.0, 100.0, 100.0), 100 * _Ra),
        ),
        (
            "a frame turned by 27°, conductivities (4, 1, 1) beside (300, 100, 100)",
            _turned(27π / 180),
            (PerAxis(4.0, 1.0, 1.0), _Ra),
            (
                PerAxis(300.0, 100.0, 100.0),
                _rot(27π / 180) *
                SMatrix{2,2}(Diagonal(SVector(300.0, 100.0))) *
                _rot(27π / 180)',
            ),
        ),
        (
            "grain_along(1; radial = 2), conductivities (1, 1, 1) beside (100, 1, 1)",
            grain_along(1; radial = 2),
            (PerAxis(1.0, 1.0, 1.0), SMatrix{2,2}(1.0I)),
            (PerAxis(100.0, 1.0, 1.0), SMatrix{2,2}(Diagonal(SVector(100.0, 1.0)))),
        ),
    ),
    s in (0.0, 0.35)

    mesh = box_mesh(0:1.0:4.0, 0:1.0:4.0; transform = _shear2(s), fixed = true)
    e = _interface_errors(
        mesh,
        normalize(SVector(1.0, -s)),
        SVector(2.0, 0.0),
        orientation,
        side1,
        side2;
        t = SVector(1.0, 1.0),
    )
    @info "transmission field under $(name), shear $(s)" e.flux e.gradient
    @test e.flux < 1e-12
    @test e.gradient < 1e-12
end

@testset "piecewise-affine fields across a planar interface: exact on sheared hexahedra under $(name), shear $(s)" for (
        name,
        side1,
        side2,
    ) in (
        (
            "a frame off the coordinate directions, conductivities (4, 1, 2) beside 100 times them",
            (PerAxis(4.0, 1.0, 2.0), _A1),
            (PerAxis(400.0, 100.0, 200.0), 100 * _A1),
        ),
        (
            "a frame off the coordinate directions, conductivities (4, 1, 2) beside (300, 100, 200)",
            (PerAxis(4.0, 1.0, 2.0), _A1),
            (
                PerAxis(300.0, 100.0, 200.0),
                _sym(
                    _rot3(π / 6, π / 5) *
                    SMatrix{3,3}(Diagonal(SVector(300.0, 100.0, 200.0))) *
                    _rot3(π / 6, π / 5)',
                ),
            ),
        ),
    ),
    s in (0.0, 0.35)

    mesh = box_mesh(0:1.0:4.0, 0:1.0:4.0, 0:1.0:2.0; transform = _shear3(s), fixed = true)
    e = _interface_errors(
        mesh,
        normalize(SVector(1.0, -s, -0.3s)),
        SVector(2.0, 0.0, 0.0),
        _rot3(π / 6, π / 5),
        side1,
        side2;
        t = SVector(1.0, 1.0, -0.5),
    )
    @info "transmission field on sheared hexahedra under $(name), shear $(s)" e.flux e.gradient
    @test e.flux < 1e-12
    @test e.gradient < 1e-12
end

# Whether `x` is the point `y`, up to the round-off of computed centroids.
_at(x, y) = norm(x - y) < 1e-12

# The cell centered at `x`.
_cell(r, x) = only(i for i = 1:n_cells(r.topo) if _at(r.g.cell_center[i], x))

# The face between the center of 3×3 unit squares and its right neighbour
# under a frame turned by 27°: every cell holds a solid of the conductivities
# (4, 1, 1) along the axes but the neighbour, which holds one of ε times them.
function _insulating_neighbour(ε)
    T(x) = 600.0 + 30x[1] - 20x[2] + 5x[1] * x[2]
    r = _composed_conduction(
        box_mesh(0:1.0:3.0, 0:1.0:3.0; fixed = true),
        T,
        _turned(27π / 180),
        (PerAxis(4.0, 1.0, 1.0), PerAxis(4ε, ε, ε));
        solid = x -> _at(x, SVector(2.5, 1.5)) ? 2 : 1,
        validate = ε > 0,
    )
    (; topo, c) = r
    i, j = _cell(r, SVector(1.5, 1.5)), _cell(r, SVector(2.5, 1.5))
    f = only(f for f in topo.cells[i].faces if j in topo.faces[f].cells)
    return (; r, i, j, f, q = c.F_energy[f], ∇T = cell_gradient(c, Val(2), i))
end

@testset "an insulating neighbour: the face flux vanishes with it, the gradient is continuous through the limit row" begin
    fluxes = [abs(_insulating_neighbour(ε).q) / ε for ε in (1e-3, 1e-6, 1e-9)]
    @test maximum(fluxes) < 2 * minimum(fluxes)
    zero_limit = _insulating_neighbour(0.0)
    @test zero_limit.q == 0
    for k in (zero_limit.r.c.F_energy, zero_limit.r.c.gradient)
        @test all(isfinite, k)
    end
    # The neighbour's conductivities are ε times the cell's along every axis of
    # the frame both share, so its conductivity normal to the face is ε times
    # the cell's: through the switch to the limit row, and from above the
    # switch to zero.
    τ = Pyrolysis.Kernels.INSULATING_NEIGHBOUR
    above, below =
        _insulating_neighbour(τ * (1 + 1e-6)), _insulating_neighbour(τ * (1 - 1e-6))
    scale = norm(above.∇T)
    @info "the insulating neighbour" fluxes = join(fluxes, ", ") switch =
        norm(above.∇T - below.∇T) / scale limit =
        norm(_insulating_neighbour(1e-11).∇T - zero_limit.∇T) / scale
    @test norm(above.∇T - below.∇T) < 1e-9 * scale
    @test norm(_insulating_neighbour(1e-11).∇T - zero_limit.∇T) < 1e-9 * scale
end

# 3×3 unit squares under a frame turned by 27°: every cell holds a solid of the
# conductivities (4, 1, 1) along the axes but the corner cell at the origin,
# which holds one that does not conduct.
_insulating_corner(T) = _composed_conduction(
    box_mesh(0:1.0:3.0, 0:1.0:3.0; fixed = true),
    T,
    _turned(27π / 180),
    (PerAxis(4.0, 1.0, 1.0), PerAxis(0.0, 0.0, 0.0));
    solid = x -> _at(x, SVector(0.5, 0.5)) ? 2 : 1,
    validate = false,
)

@testset "an insulating cell at the boundary: no conducted heat, its trace pinned" begin
    T(x) = 600.0 + 30x[1] - 20x[2]
    r = _insulating_corner(T)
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

# Whether `x` lies in the closed unit square centred at `y`.
_on_cell(x, y) = maximum(abs, x - y) <= 0.5 + 1e-12

# The center and corners of 3×3 unit squares conduct with k = 1 along every
# axis, the center's x-neighbours as Kx = [1 c; c 1+c²] and its y-neighbours as
# Ky = [1+c² c; c 1]: the edge cells hold a solid of the two tensors' common
# principal values λ₊ = 1 + c²/2 + c√(1 + c²/4) and λ₋ = 1/λ₊ (det = 1),
# under a frame of the face centre that is Kx's principal axes at the
# x-neighbours' faces, Ky's at the y-neighbours', and the identity elsewhere
# (no face touches two edge cells; the major axis of [a b; b d] lies at
# atan(2b, a − d)/2). The neighbours' images are collinear at c = 2, where no
# fit over them determines the gradient.
function _collinear(c)
    λ = 1 + c^2 / 2 + c * sqrt(1 + c^2 / 4)
    x_edge(x) = _on_cell(x, SVector(0.5, 1.5)) || _on_cell(x, SVector(2.5, 1.5))
    y_edge(x) = _on_cell(x, SVector(1.5, 0.5)) || _on_cell(x, SVector(1.5, 2.5))
    frame(x) =
        x_edge(x) ? _turned(atan(2c, -c^2) / 2) :
        y_edge(x) ? _turned(atan(2c, c^2) / 2) : SMatrix{3,3}(1.0I)
    r = _composed_conduction(
        box_mesh(0:1.0:3.0, 0:1.0:3.0; fixed = true),
        x -> 600.0 + 30x[1] - 20x[2] + 5x[1] * x[2],
        frame,
        (1.0, PerAxis(λ, 1 / λ, 1 / λ));
        solid = x -> x_edge(x) || y_edge(x) ? 2 : 1,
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
            @info "one-sided quotients at c = $(c), h = $(h), against the centered one" above =
                norm(above - at) / h / centered below = norm(at - below) / h / centered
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

# The principal values (5 ± 3√2)/2 of [1 −1.5; −1.5 4] and the frame of its
# principal axes, the major one at atan(−3, −3)/2 in the plane: [4 1.5; 1.5 1]
# is the same tensor turned by 90°, its principal values swapped in that
# frame.
const _checkerboard_values = ((5 + 3sqrt(2)) / 2, (5 - 3sqrt(2)) / 2)
const _checkerboard_frame = _turned(atan(-3.0, -3.0) / 2)

# Bound preservation is a separate property: rotated anisotropy gives negative
# coupling coefficients. The record below documents them; it asserts only
# conservation.
@testset "monotonicity record: $(name)" for (name, mesh, orientation, k, solid) in (
    (
        "a frame turned by 30°, conductivities (4, 1, 1), on 5×5 unit squares",
        box_mesh(0:1.0:5.0, 0:1.0:5.0; fixed = true),
        _turned(π / 6),
        (PerAxis(4.0, 1.0, 1.0),),
        x -> 1,
    ),
    (
        "the principal axes of [1 −1.5; −1.5 4], the principal values swapped in a checkerboard of 4×4 unit squares",
        box_mesh(0:1.0:4.0, 0:1.0:4.0; fixed = true),
        _checkerboard_frame,
        (
            PerAxis(
                _checkerboard_values[1],
                _checkerboard_values[2],
                _checkerboard_values[2],
            ),
            PerAxis(
                _checkerboard_values[2],
                _checkerboard_values[1],
                _checkerboard_values[1],
            ),
        ),
        x -> isodd(floor(Int, x[1]) + floor(Int, x[2])) ? 1 : 2,
    ),
)
    R = _rate_matrix(_composed_conduction(mesh, x -> 600.0, orientation, k; solid))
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
# face, under the conductivities (4k, k, k) along a frame turned by 30° in the
# plane, whose in-plane tensor is k R diag(4, 1) Rᵀ, on a distorted mesh: the
# field, its source, the conductivities and the distortion are the
# verification suite's (V-MMS-06 integrates the same problem to its steady
# state).
include(joinpath(@__DIR__, "..", "verification", "exact", "planar_mms.jl"))

function _poisson_error(n)
    s = SolidComponent(
        :s,
        ρ = PLANAR_MMS_ρ,
        c = PLANAR_MMS_c,
        k = PerAxis(4PLANAR_MMS_k, PLANAR_MMS_k, PLANAR_MMS_k),
    )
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
        orientation = _turned(π / 6),
    )
    cp = setup(problem; sources = VolumetricSources(nothing, planar_mms_source))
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

@testset "a steady manufactured solution under a frame turned by 30°, conductivities (4k, k, k), on a distorted mesh: second order" begin
    errors = [_poisson_error(n) for n in (8, 16, 32, 64)]
    l2 = first.(errors)
    linf = last.(errors)
    orders = log2.(l2[1:(end-1)] ./ l2[2:end])
    @info "steady manufactured solution at 8, 16, 32 and 64 cells a side" l2 =
        join(l2, ", ") linf = join(linf, ", ") orders = join(orders, ", ")
    # The order of the L² error is asserted from 16 → 32 on. The pair 8 → 16 is
    # reported: on 8 cells a side nearly half the cells lie beside the held
    # sides, where the fitted gradients, second order with the held
    # temperatures among their data, lower that rung's error the most.
    @test all(>=(1.9), orders[2:end])
    # The largest error is one-sided at the coarsest pairs and second order once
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

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))

const _mixed = (
    left = DirichletThermalBC(350.0),
    right = HeatFluxBC(1e3),
    bottom = AdiabaticBC(),
    top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),
)
const _insulated = (
    left = AdiabaticBC(),
    right = AdiabaticBC(),
    bottom = AdiabaticBC(),
    top = AdiabaticBC(),
)

# A solid of conductivity `k` (a number, a function of temperature, or a
# `PerAxis` of them under `orientation`) on `mesh` at the temperatures `T`,
# under the thermal conditions `thermal` (by default held at 350 K on the
# left, given 1 kW/m² on the right, insulated below and heated radiatively
# above), set up with `options`.
function _interface_setup(
    mesh;
    k = 1.0,
    orientation = nothing,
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
        orientation = orientation,
    )
    return setup(problem; energy_state = energy, options...)
end

# The residual of a set-up problem at its initial state, with its
# contributions.
function _residual(cp; t = 0.0)
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, t, cp.ws)
    return du, cp.ws.contributions
end

# Whether the conduction kernel of a set-up problem takes the two-point form
# holding the material's frames, with no held-face or mirror table, and the
# thermal boundary conducts two-point with the same frames.
function _two_point_framed(cp)
    k = find_kernel(ConductionKernel, cp.def.kernels)
    b = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    return k isa ConductionKernel{<:TwoPoint{<:FaceFrames},true,Nothing,Nothing} &&
           k.frames.frames.held === nothing &&
           b.frames isa TwoPoint{<:FaceFrames}
end

# Two unit squares side by side under grain_along(1; radial = 2), insulated,
# at 300 K and 400 K: the left holds a solid of the conductivities (1, 1, 1)
# along the axes, the right one of (100, 1, 1). The boxes are K-orthogonal:
# after one residual, the flux across the shared face, and whether the
# conduction kernel and the thermal boundary take the two-point form with the
# frames.
function _series_resistance()
    mesh = box_mesh([0.0, 1.0, 2.0], [0.0, 1.0])
    tags = boundary_tags(mesh.topology)
    left(x) = x[1] < 1
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(
            name = :solid,
            components = (
                SolidComponent(:s₁, ρ = 1000.0, c = 1000.0, k = PerAxis(1.0, 1.0, 1.0)),
                SolidComponent(:s₂, ρ = 1000.0, c = 1000.0, k = PerAxis(100.0, 1.0, 1.0)),
            ),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{Tuple(tags)}(Tuple(AdiabaticBC() for _ in tags)),
        ),
        T_initial = x -> left(x) ? 300.0 : 400.0,
        ξ_initial = [x -> left(x) ? 1000.0 : 0.0, x -> left(x) ? 0.0 : 1000.0],
        tspan = (0.0, 1.0),
        orientation = grain_along(1; radial = 2),
    )
    cp = setup(problem)
    _, c = _residual(cp)
    topo = cp.def.setup.topology
    f = only(f for f = 1:n_faces(topo) if topo.faces[f].cells[2] != 0)
    return c.F_energy[f], _two_point_framed(cp)
end

@testset "two unit squares, (1, 1, 1) beside (100, 1, 1) along grain_along(1; radial = 2): the series-resistance flux" begin
    q, two_point = _series_resistance()
    @info "the series-resistance flux" q
    @test two_point
    @test q ≈ -100 / (0.5 / 1 + 0.5 / 100) rtol = 1e-12
    @test q ≈ -198.019801980 rtol = 1e-11
end

# Central differences of the residual over every column, the step 1e-7 of the
# unknown and at least 1e-9. A mass that is exactly zero (a component a cell
# does not hold) is differenced from below, its step 1e-7 of the cell's
# masses: above zero the derived state reads the mass through its positive
# part, which is not linear up to a small fraction of the cell's mass
# (`positive_part`), and a step of 1e-9 kg is below the round-off of the
# cell's residual. Below zero the positive part is zero, and its slope at zero
# is zero from either side.
function _central_differences(cp, u; t = 0.0)
    L = cp.def.layout
    nc = n_components(L)
    below = Dict{Int,Float64}()
    for i = 1:n_cells(L), j = 1:nc
        m = mass_index(L, i, j)
        u[m] == 0 || continue
        below[m] = max(1e-7 * sum(k -> abs(u[mass_index(L, i, k)]), 1:nc), 1e-9)
    end
    J = zeros(length(u), length(u))
    du_0, du_p, du_m, v = similar(u), similar(u), similar(u), copy(u)
    residual!(du_0, u, cp.def, t, cp.ws)
    for j in eachindex(u)
        if haskey(below, j)
            h = below[j]
            v[j] = u[j] - h
            residual!(du_m, v, cp.def, t, cp.ws)
            J[:, j] .= (du_0 .- du_m) ./ h
        else
            h = max(1e-7 * abs(u[j]), 1e-9)
            v[j] = u[j] + h
            residual!(du_p, v, cp.def, t, cp.ws)
            v[j] = u[j] - h
            residual!(du_m, v, cp.def, t, cp.ws)
            J[:, j] .= (du_p .- du_m) ./ (2h)
        end
        v[j] = u[j]
    end
    return J
end

# The dense Jacobian equals central differences to their truncation error and, but for
# the columns of the positions the closure holds, has its nonzeros inside the pattern
# and equals the colored Jacobian per entry.
function _derivatives(cp; t = 0.0)
    u = cp.u0
    Jd = dense_jacobian(cp.def, cp.ws, u, t)
    J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, t)
    @test all(isfinite, Jd)
    Jd_free = without_held_columns(Jd, cp, u, t; J)
    @test isempty(missing_entries(Jd_free, cp.jacobian.pattern))
    @test compare_entries(Matrix(J), Jd_free; rtol = 1e-12).passed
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
        @allocated(jacobian!(J, cp.jacobian, u, t)),
    )
end

const _kT = T -> 1.0 + 0.002 * (T - 500.0)

# Laws of temperature, each one function object: k(T) times 4, 100 and 300.
_kT4(T) = 4 * _kT(T)
_kT100(T) = 100 * _kT(T)
_kT300(T) = 300 * _kT(T)

# Two solids of conductivities `k1` and `k2` (numbers, laws of temperature, or
# `PerAxis` of them under `orientation`), both of 1000 kg/m³ and
# 1000 J/(kg·K), on `mesh`: the cells whose centres satisfy `first_side` hold
# the first, the others the second. The conductivity is mixed in parallel, so
# that a cell holding one solid conducts as that solid and the mixture is
# linear in the masses. At the temperatures `T` under the conditions
# `thermal` (by default those of `_interface_setup`), set up with `options`.
function _two_solid_setup(
    mesh;
    k1,
    k2,
    first_side,
    orientation = nothing,
    T = x -> 500.0 + 30x[1] - 20x[2] + 5x[1] * x[2],
    thermal = _mixed,
    energy = :temperature,
    options...,
)
    material = Material(
        name = :two_solids,
        components = (
            SolidComponent(:first, ρ = 1000.0, c = 1000.0, k = k1),
            SolidComponent(:second, ρ = 1000.0, c = 1000.0, k = k2),
        ),
        reactions = (),
        mixing = MaterialMixing(k = PARALLEL),
    )
    problem = PyrolysisProblem(;
        mesh = mesh,
        material = material,
        bc_set = BoundaryConditionSet(; thermal),
        T_initial = T,
        ξ_initial = [x -> first_side(x) ? 1000.0 : 0.0, x -> first_side(x) ? 0.0 : 1000.0],
        tspan = (0.0, 1.0),
        orientation,
    )
    return setup(problem; energy_state = energy, options...)
end

# Whether the conduction kernel of a set-up problem holds the material's
# frames.
_frames_held(cp) =
    typeof(find_kernel(ConductionKernel, cp.def.kernels)).parameters[1] <: FaceFrames

@testset "a line's conduction kernel holds no frames: one conductivity per cell" begin
    mesh = uniform_mesh(0.01, 4)
    topo = mesh.topology
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, reduce(vcat, mesh.positions), 1.0, topo)
    kernel = ConductionKernel(topo, g0)
    @test kernel.frames === nothing
    @test kernel isa ConductionKernel{Nothing,false}
end

# A solid of k(T) on sheared quadrilaterals, fixed or moving under the
# potential closure: the dense Jacobian inside the pattern, equal to the
# colored one and to central differences, and no allocations.
function _plain_derivatives(moving, energy)
    mesh = box_mesh(0:0.25:1.0, 0:0.25:1.0; transform = _shear2(0.35), fixed = !moving)
    options =
        moving ? (use_ale = true, closure = :potential, slip = (:left => 1, :right => 1)) :
        (;)
    cp = _interface_setup(mesh; k = _kT, energy, options...)
    _derivatives(cp)
    r, j = _allocations(cp)
    @test r == 0
    @test j == 0
end

@testset "a solid of k(T), $(name), $(energy) form: derivatives inside the pattern, equal to the colored Jacobian and central differences, no allocations" for (
        name,
        moving,
    ) in (
        ("fixed mesh", false),
        ("potential closure", true),
    ),
    energy in (:temperature, :enthalpy)

    _plain_derivatives(moving, energy)
end

# Under the frame turned by 27° in the plane, the conductivities (4, 1, 1) k(T)
# along its axes where x − 0.35y < 1/2 and (300, 100, 100) k(T) beyond, on
# sheared quadrilaterals: the anisotropy ratio changes across the interface,
# so the images of the cells beside it read both sides' tensors.
function _two_ratio_derivatives(energy)
    cp = _two_solid_setup(
        box_mesh(0:0.25:1.0, 0:0.25:1.0; transform = _shear2(0.35), fixed = true);
        k1 = PerAxis(_kT4, _kT, _kT),
        k2 = PerAxis(_kT300, _kT100, _kT100),
        first_side = x -> x[1] - 0.35x[2] < 0.5,
        orientation = _rot3(27π / 180, 0.0),
        energy,
    )
    @test _frames_held(cp)
    _derivatives(cp)
    r, j = _allocations(cp)
    @test r == 0
    @test j == 0
end

@testset "anisotropy ratios that change across an interface under one frame with k(T), $(energy) form: derivatives through the images, the pattern, no allocations" for energy in
                                                                                                                                                                        (
    :temperature,
    :enthalpy,
)
    _two_ratio_derivatives(energy)
end

# The laws λ₊ k(T) and λ₋ k(T), λ± = 3 ± 2√2 the principal values of
# [1 2; 2 5] and [5 2; 2 1], each one function object.
_kT_major(T) = (3 + 2sqrt(2)) * _kT(T)
_kT_minor(T) = (3 - 2sqrt(2)) * _kT(T)

# The frames of the principal axes of [1 2; 2 5] (λ₊ along (1, 1 + √2)) and of
# [5 2; 2 1] (λ₊ along (1 + √2, 1)), the depth third.
const _transition_x_frame = let v = normalize(SVector(1.0, 1 + sqrt(2)))
    SMatrix{3,3}(v[1], v[2], 0.0, -v[2], v[1], 0.0, 0.0, 0.0, 1.0)
end
const _transition_y_frame = let v = normalize(SVector(1.0, 1 + sqrt(2)))
    SMatrix{3,3}(v[2], v[1], 0.0, -v[1], v[2], 0.0, 0.0, 0.0, 1.0)
end

# On 3×3 unit squares, the frame at a face of the x-neighbours of the center
# (the cells centred at (0.5, 1.5) and (2.5, 1.5)) is `_transition_x_frame`,
# at a face of its y-neighbours `_transition_y_frame`, elsewhere the identity:
# no face touches two of these cells.
function _transition_frame(x)
    beside(c) = abs(norm(x - SVector(c)) - 0.5) < 1e-12
    (beside((0.5, 1.5)) || beside((2.5, 1.5))) && return _transition_x_frame
    (beside((1.5, 0.5)) || beside((1.5, 2.5))) && return _transition_y_frame
    return SMatrix{3,3}(1.0I)
end

# The center of 3×3 unit squares in the transition of its regularization: the
# center and the corners conduct k(T) along every axis, the four edge cells
# (λ₊, λ₋, λ₋) k(T) along the axes of their frames, [1 2; 2 5] k(T) in the
# x-neighbours and [5 2; 2 1] k(T) in the y-neighbours, which put the
# center's neighbour images on one line. Its fit's normalized determinant lies
# between GRADIENT_SPAN and GRADIENT_SUPPORT and moves with the temperatures
# through k(T).
function _transition_derivatives(energy)
    edge(x) = any(c -> _at(x, SVector(c)), ((0.5, 1.5), (2.5, 1.5), (1.5, 0.5), (1.5, 2.5)))
    cp = _two_solid_setup(
        box_mesh(0:1.0:3.0, 0:1.0:3.0; fixed = true);
        k1 = PerAxis(_kT, _kT, _kT),
        k2 = PerAxis(_kT_major, _kT_minor, _kT_minor),
        first_side = x -> !edge(x),
        orientation = _transition_frame,
        T = x -> 500.0 + 3x[1] - 2x[2] + 0.5x[1] * x[2],
        energy,
    )
    @test _frames_held(cp)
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
    return support
end

@testset "derivatives through the regularization's transition: $(energy) form" for energy in
                                                                                   (
    :temperature,
    :enthalpy,
)
    support = _transition_derivatives(energy)
    @info "the regularization's transition, $(energy) form" support
end

# 3×3 insulated unit squares under the frame turned by 27° in the plane, the
# conductivities (4, 1, 1) along its axes but in the right neighbour of the
# center, which holds a solid of (4ε, ε, ε).
_insulating_neighbour_setup(ε) = _two_solid_setup(
    box_mesh(0:1.0:3.0, 0:1.0:3.0; fixed = true);
    k1 = PerAxis(4.0, 1.0, 1.0),
    k2 = PerAxis(4ε, ε, ε),
    first_side = x -> !_at(x, SVector(2.5, 1.5)),
    orientation = _rot3(27π / 180, 0.0),
    thermal = _insulated,
)

# The right neighbour's datum in the center's fit switches to the limit row at
# ε = INSULATING_NEIGHBOUR. Across the switch the Jacobian changes only as the
# neighbour's conductivity does.
function _limit_row_derivatives()
    τ = Pyrolysis.Kernels.INSULATING_NEIGHBOUR
    above = _insulating_neighbour_setup(τ * (1 + 1e-6))
    below = _insulating_neighbour_setup(τ * (1 - 1e-6))
    @test _frames_held(above)
    J_above = dense_jacobian(above.def, above.ws, above.u0, 0.0)
    J_below = dense_jacobian(below.def, below.ws, below.u0, 0.0)
    across = compare_entries(J_above, J_below; rtol = 3e-6)
    @test across.passed
    _derivatives(_insulating_neighbour_setup(1e-9))
    _derivatives(_insulating_neighbour_setup(1e-13))
    return across
end

@testset "derivatives through the insulating neighbour's limit row" begin
    across = _limit_row_derivatives()
    @info "the Jacobian across the insulating cutoff" across.worst_ratio across.worst_index
end

# A dual number with one partial, `seed`.
_Seeded(x, seed) = ForwardDiff.Dual{Nothing}(x, seed)

# The center's gradient on 3×3 unit squares of one conductivity per cell, the
# cells at 600 + 30x − 20y + 5xy K, with the cell conductivities `k`
# (plain or dual) set before the kernel runs: the right neighbour's normal
# conductivity is then exactly `k[right]/k[center]` times the center's.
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
    kernel = ConductionKernel(topo, g0)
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
# and a hotter one, under the frame turned by 60° in the plane with the
# conductivities (4, 1, 1) k(T) along its axes: the conductivity normal to the
# top face is the top cell's n·K n = k(T) (4 sin²60° + cos²60°), unfloored,
# and every cell's gradient is a regularized fit, its neighbours lying along
# one direction only.
function _column_outputs()
    cp = _interface_setup(
        box_mesh([0.0, 0.25], 0:0.25:1.0; fixed = true);
        k = PerAxis(_kT4, _kT, _kT),
        orientation = _rot3(π / 3, 0.0),
    )
    @test _frames_held(cp)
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
    normal = 4sin(π / 3)^2 + cos(π / 3)^2
    @test snapshot_times(sol) == [0.0, 1.0]
    @test x.surface_conductivity ≈ [_kT(snapshot(sol, k).T[i]) * normal for k = 1:2] rtol = 1e-12
    @test x.regularized_gradients == [4, 4]
    @test all(<(1e-12), abs.(x.gradient_support))
    return x
end

@testset "saved outputs read the assembled quantities: the surface conductivity normal to the face, the gradient support" begin
    x = _column_outputs()
    @info "a column one cell wide under the frame turned by 60°" x.surface_conductivity x.gradient_support
end

# ============================================================================
# A layered manufactured solution
# ============================================================================

# The plane s = n·x − c₀ = 0 through grid nodes splits the domain into the
# conductivities K₁ and K₂, any two symmetric positive-definite tensors. With
# b a bubble vanishing on the outline,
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
# every face, under the uniform frame `orientation` with the conductivities
# `k1` along its axes on the first side of the plane and `k2` beyond: two
# solids, each cell holding the one of its side. K₁ and K₂ of the exact field
# are the in-plane blocks of Σ_a k_a ê_a ê_aᵀ (`physical_tensor`). The
# conduction kernel holds the frames: in the two-point form where `two_point`
# (a grid the frame lies along), with its fits otherwise.
function _layered_error(domain, orientation, k1, k2, two_point)
    mesh, bubble, gradb, n, c0 = domain
    D = length(n)
    Q = Pyrolysis.Problem.material_frame(orientation, zero(SVector{D,Float64}))
    K(k) = physical_tensor(collect(k), Q)[SOneTo(D), SOneTo(D)]
    L = _Layered(K(k1), K(k2), n, c0, bubble, gradb)
    tags = Tuple(boundary_tags(mesh.topology))
    held = DirichletThermalBC(300.0)
    cp = _two_solid_setup(
        mesh;
        k1 = PerAxis(k1...),
        k2 = PerAxis(k2...),
        first_side = x -> dot(n, x) < c0,
        orientation,
        T = x -> 300.0,
        thermal = NamedTuple{tags}(Tuple(held for _ in tags)),
        sources = VolumetricSources(
            nothing,
            (x, t) -> _layered_source(L, ForwardDiff.value.(x)),
        ),
    )
    @test two_point ? _two_point_framed(cp) : _frames_held(cp)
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

# The L² orders of every pair of sizes and the finest L∞ order, each at least
# 1.9.
function _layered_orders(label, domain, orientation, k1, k2, sizes, two_point)
    errors = [_layered_error(domain(n), orientation, k1, k2, two_point) for n in sizes]
    l2, linf = first.(errors), last.(errors)
    orders = log2.(l2[1:(end-1)] ./ l2[2:end])
    finest = log2(linf[end-1] / linf[end])
    @info "layered manufactured solution, $(label), $(join(sizes, ", ")) cells a side" l2 =
        join(l2, ", ") orders = join(orders, ", ") finest_linf_order = finest
    @test all(>=(1.9), orders)
    @test finest >= 1.9
end

# The frames: turned by 27° in the plane; turned by π/5 about the first
# direction, then by π/6 about the third.
const _layered_turn = _rot3(27π / 180, 0.0)
const _layered_turn3 = _rot3(π / 6, π / 5)

@testset "a layered manufactured solution: second order with $(name) on $(family)" for (
    family,
    domain,
    name,
    orientation,
    k1,
    k2,
    sizes,
    two_point,
) in (
    (
        "sheared quadrilaterals",
        n -> _sheared_domain(n, 0.35),
        "(4, 1, 1) beside 100 times it under a frame turned by 27°",
        _layered_turn,
        (4.0, 1.0, 1.0),
        (400.0, 100.0, 100.0),
        (8, 16, 32, 64),
        false,
    ),
    (
        "sheared quadrilaterals",
        n -> _sheared_domain(n, 0.35),
        "(4, 1, 1) beside (300, 100, 100) under a frame turned by 27°, the anisotropy changing across the plane",
        _layered_turn,
        (4.0, 1.0, 1.0),
        (300.0, 100.0, 100.0),
        (8, 16, 32, 64),
        false,
    ),
    (
        "distorted quadrilaterals",
        _distorted_domain,
        "(4, 1, 1) beside 100 times it under a frame turned by 27°",
        _layered_turn,
        (4.0, 1.0, 1.0),
        (400.0, 100.0, 100.0),
        (8, 16, 32, 64),
        false,
    ),
    (
        "distorted quadrilaterals",
        _distorted_domain,
        "(4, 1, 1) beside (300, 100, 100) under a frame turned by 27°, the anisotropy changing across the plane",
        _layered_turn,
        (4.0, 1.0, 1.0),
        (300.0, 100.0, 100.0),
        (8, 16, 32, 64, 128),
        false,
    ),
    (
        "orthogonal quadrilaterals",
        n -> _sheared_domain(n, 0.0),
        "(1, 1, 1) beside (1, 100, 1) under grain_along(1; radial = 2), aligned with the grid",
        grain_along(1; radial = 2),
        (1.0, 1.0, 1.0),
        (1.0, 100.0, 1.0),
        (8, 16, 32, 64, 128, 256),
        true,
    ),
    (
        "sheared hexahedra",
        n -> _sheared_domain(n, 0.35; D = 3),
        "(4, 1, 2) beside 100 times it under a turned frame",
        _layered_turn3,
        (4.0, 1.0, 2.0),
        (400.0, 100.0, 200.0),
        (4, 8, 16, 32),
        false,
    ),
    (
        "sheared hexahedra",
        n -> _sheared_domain(n, 0.35; D = 3),
        "(4, 1, 2) beside (300, 100, 200) under a turned frame, the anisotropy changing across the plane",
        _layered_turn3,
        (4.0, 1.0, 2.0),
        (300.0, 100.0, 200.0),
        (4, 8, 16, 32),
        false,
    ),
)
    _layered_orders("$(name) on $(family)", domain, orientation, k1, k2, sizes, two_point)
end

# ============================================================================
# Symmetry faces: the mirror datum
# ============================================================================

using Pyrolysis.Kernels: _normal_equations

# A solid of conductivity `k` (a number, or a `PerAxis` under `orientation`)
# on `mesh` under the thermal conditions `thermal`, its `:left` a symmetry tag
# unless `symmetry` says otherwise.
function _symmetric_setup(
    mesh;
    k = 1.0,
    orientation = nothing,
    symmetry = (:left,),
    thermal = (top = HeatFluxBC(2e4), right = ConvectiveBC(h = 10.0, T_inf = 300.0)),
    options...,
)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = k)
    problem = PyrolysisProblem(;
        mesh = mesh,
        material = Material(name = :solid, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(; thermal, symmetry),
        T_initial = x -> 500.0 + 30x[1] - 20x[2] + 5x[1] * x[2],
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
        orientation,
    )
    return setup(problem; options...)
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

function _symmetry_refusals()
    box = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0])
    # Under the conductivities (4, 1, 1): a frame turned by 30° in the plane,
    # whose first axis the normal of :left is not along, is refused; the frame
    # along the mesh's directions is accepted, on the box in the two-point form
    # (no mirror table), and with its rows sheared by 0.5°, which keeps :left
    # normal to the first axis and puts the box off K-orthogonality, with the
    # frames and the mirror table of :left.
    @test_throws "not a principal direction of the material's frame" _symmetric_setup(
        box;
        k = PerAxis(4.0, 1.0, 1.0),
        orientation = _rot3(π / 6, 0.0),
    )
    aligned = _symmetric_setup(
        box;
        k = PerAxis(4.0, 1.0, 1.0),
        orientation = grain_along(1; radial = 2),
    )
    @test _two_point_framed(aligned)
    rows = box_mesh(
        [0.0, 0.3, 0.6, 1.0],
        [0.0, 0.4, 1.0];
        transform = p -> SVector(p[1], p[2] + tand(0.5) * p[1]),
    )
    sheared = _symmetric_setup(
        rows;
        k = PerAxis(4.0, 1.0, 1.0),
        orientation = grain_along(1; radial = 2),
    )
    @test _frames_held(sheared)
    mirror = find_kernel(ConductionKernel, sheared.def.kernels).mirror
    @test mirror isa Vector{Bool}
    @test findall(mirror) == sort(boundary_faces(sheared.def.setup.topology, :left))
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
    # An oblique symmetry face: on a moving mesh the closure holds its normal, which a
    # prescribed mesh velocity, holding coordinate components alone, does not; a side
    # that is no plane has no one normal to hold.
    slanted = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0]; transform = _shear)
    @test _symmetric_setup(slanted) isa Pyrolysis.Integration.PreparedProblem
    @test _symmetric_setup(
        slanted;
        use_ale = true,
        slip = (:bottom => 2,),
        closure = :potential,
    ) isa Pyrolysis.Integration.PreparedProblem
    @test_throws "not normal to a coordinate axis: under a prescribed mesh velocity" _symmetric_setup(
        slanted;
        use_ale = true,
        correction = PrescribedCorrection((x, t) -> zero(x)),
    )
    curved = box_mesh(
        [0.0, 0.3, 0.6, 1.0],
        [0.0, 0.4, 1.0];
        transform = x -> SVector(x[1] + 0.1x[2]^2, x[2]),
    )
    @test_throws "is not a plane" _symmetric_setup(
        curved;
        use_ale = true,
        slip = (:bottom => 2,),
        closure = :potential,
    )
    # Under the column closure a symmetry face across the columns holds their ends, so
    # it is refused where the other ends are pinned, and accepted on the pinned base;
    # a face along the columns holds what the columns hold already.
    column = box_mesh([0.0, 1.0], [0.0, 0.4, 1.0])
    @test_throws "has 2 nodes at rest, held by :top" _symmetric_setup(
        column;
        symmetry = (:top,),
        thermal = (right = HeatFluxBC(2e4),),
        use_ale = true,
        closure = :column,
    )
    @test _symmetric_setup(column; use_ale = true, closure = :column) isa
          Pyrolysis.Integration.PreparedProblem
    @test _symmetric_setup(
        column;
        symmetry = (:bottom,),
        thermal = (top = HeatFluxBC(2e4),),
        use_ale = true,
        closure = :column,
    ) isa Pyrolysis.Integration.PreparedProblem
end

@testset "symmetry faces refused where the mirror cannot hold" begin
    _symmetry_refusals()
end

@testset "a symmetry tag of a moving mesh holds its normal velocity component" begin
    box = box_mesh([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 1.0])
    cp = _symmetric_setup(box; use_ale = true, closure = :potential, slip = (:bottom => 2,))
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

# A char-forming solid whose gas does not move, the wood and the char of
# conductivities `wood` and `char` [W/(m·K)] (each one law, or a law per
# material axis), the gas isotropic.
_charring(; wood = 0.15, char = 0.08) = Material(
    name = :wood,
    components = (
        SolidComponent(
            :wood,
            ρ_intrinsic = 1500.0,
            λ = 0.0,
            ρ = 500.0,
            c = 1500.0,
            k = wood,
            ε = 0.9,
        ),
        SolidComponent(
            :char,
            ρ_intrinsic = 1800.0,
            λ = 0.0,
            ρ = 150.0,
            c = 1100.0,
            k = char,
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

# The charring solid with its wood and char conducting four times as much
# along the first material axis as along the other two, (0.6, 0.15, 0.15) and
# (0.32, 0.08, 0.08); the gas conducts isotropically.
_charring_axes() =
    _charring(wood = PerAxis(0.6, 0.15, 0.15), char = PerAxis(0.32, 0.08, 0.08))

# Whether the conduction kernel of a set-up deck holds the material's frames.
_holds_face_frames(cp) =
    typeof(find_kernel(ConductionKernel, cp.def.kernels)).parameters[1] <: FaceFrames

# A frame turned in the plane by an angle odd in x and zero on the plane
# x = 0: the full domain's frames are mirror images across the plane, the
# normals of the plane's faces are principal directions, and the in-plane
# tensors carry cross terms off the plane.
_plane_turning(x) = _rot3(0.5 * sin(π * x[1] / _MW), 0.0)

# The top under a flux even in x; the outer sides convective.
_mirror_flux() =
    RadiativeFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.3 * cos(π * x[1] / _MW)))) +
    RadiativeBC(T_inf = 300.0)
_mirror_side() = ConvectiveBC(h = 15.0, T_inf = 300.0)

# A deck of the charring solid on the nodes `xs` × z under the conditions
# `thermal` (the bottom adiabatic), its temperature even in x; where
# `oriented`, the solid conducting per axis under the frame turning in the
# plane.
_mirror_problem(xs, thermal; symmetry = (), fixed = true, oriented = false) =
    PyrolysisProblem(
        mesh = box_mesh(xs, _MIRROR_Z; transform = _mirrored, fixed),
        material = oriented ? _charring_axes() : _charring(),
        bc_set = BoundaryConditionSet(; thermal, symmetry),
        T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1]^2 / _MW,
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 1.0),
        orientation = oriented ? _plane_turning : nothing,
    )

# The half domain with its :left a symmetry tag: fixed, the charring solid
# conducting per axis under the frame turning in the plane; or moving under
# the potential closure, the charring solid isotropic (an orientation needs a
# fixed mesh), the outer side a slip wall (the symmetry tag holds its nodes'
# first velocity component itself).
function _half_domain(energy; moving = false)
    problem = _mirror_problem(
        _HALF_X,
        (top = _mirror_flux(), right = _mirror_side());
        symmetry = (:left,),
        fixed = !moving,
        oriented = !moving,
    )
    options = moving ? (use_ale = true, closure = :potential, slip = (:right => 1,)) : (;)
    return setup(problem; energy_state = energy, options...)
end

# The full domain moving under the potential closure, the charring solid
# isotropic, the outer sides slip walls.
_moving_full_domain(energy) = setup(
    _mirror_problem(
        _FULL_X,
        (top = _mirror_flux(), left = _mirror_side(), right = _mirror_side());
        fixed = false,
    );
    energy_state = energy,
    use_ale = true,
    closure = :potential,
    slip = (:left => 1, :right => 1),
)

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

# Under the potential closure, the charring solid isotropic, the multipliers
# are set consistent on both sides; the node velocities and every row are
# compared there and at multipliers moved off the consistent ones, mirrored,
# where the multipliers' rows are of physical size.
function _half_against_full_moving(energy)
    half, full = _half_domain(energy; moving = true), _moving_full_domain(energy)
    Lh, Lf = half.def.layout, full.def.layout
    @test closure_unknowns(Lh) === :multipliers
    @test closure_unknowns(Lf) === :multipliers
    @test findall(find_kernel(ConductionKernel, half.def.kernels).mirror) ==
          sort(boundary_faces(half.def.setup.topology, :left))
    @test find_kernel(ConductionKernel, full.def.kernels).mirror === nothing
    # The meshes are each other's images, exactly.
    xh, xf = half.problem.mesh.positions, full.problem.mesh.positions
    @test all(nd -> xh[nd] == xf[_NODE_IMAGES[nd][1]], eachindex(xh))
    @test all(nd -> xh[nd] == SVector(-1, 1) .* xf[_NODE_IMAGES[nd][2]], eachindex(xh))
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

# The residual and the dense Jacobian finite and, but for the columns of the positions
# the closure holds, the dense Jacobian inside the pattern and the colored Jacobian
# equal to it per entry, at `u`.
function _contained(cp, u; t = 0.3)
    @test all(isfinite, _rows_at(cp, u; t))
    Jd = dense_jacobian(cp.def, cp.ws, u, t)
    @test all(isfinite, Jd)
    J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, t)
    Jd_free = without_held_columns(Jd, cp, u, t; J)
    @test isempty(missing_entries(Jd_free, cp.jacobian.pattern))
    @test compare_entries(Matrix(J), Jd_free; rtol = 1e-12).passed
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

# The half domain, fixed under the material's frames or moving isotropic: the
# residual and both Jacobians at its states, and on the moving mesh at its
# trial states.
function _symmetric_containment(energy, moving)
    cp = _half_domain(energy; moving)
    @test _holds_face_frames(cp) == !moving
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
    cp = _half_domain(energy; moving)
    @test _holds_face_frames(cp) == !moving
    r, j = _allocations(cp)
    @test r == 0
    @test j == 0
end

@testset "containment with a symmetry face, $(name): $(energy) form" for (name, moving) in
                                                                         (
        (
            "a fixed mesh, the charring solid per axis under a frame turning in the plane",
            false,
        ),
        ("the potential closure, the charring solid isotropic", true),
    ),
    energy in (:temperature, :enthalpy)

    _symmetric_containment(energy, moving)
end

@testset "no allocations with a symmetry face, $(name): $(energy) form" for (
        name,
        moving,
    ) in (
        (
            "a fixed mesh, the charring solid per axis under a frame turning in the plane",
            false,
        ),
        ("the potential closure, the charring solid isotropic", true),
    ),
    energy in (:temperature, :enthalpy)

    _symmetric_allocations(energy, moving)
end

# ============================================================================
# The axis of a meridian section: the mirror datum
# ============================================================================

# The kernel `k` without its mirror table.
_unmirrored(k::ConductionKernel{A,F,C}) where {A,F,C} =
    ConductionKernel{A,F,C}(k.d_floor, k.frames, k.contact)

# A 3 × 2 meridian section of a cylinder 1 m in radius and height: the cells
# of its first column on the axis, their centres at r = 0.15 m. Its rows
# sheared by `shear` degrees (z + tan(shear) r) keep the axis at r = 0 and its
# faces normal to e_r, and put the section off K-orthogonality.
_meridian(; shear = 0.0) = box_mesh(
    [0.0, 0.3, 0.6, 1.0],
    [0.0, 0.4, 1.0];
    coordinates = Cylindrical(),
    transform = p -> SVector(p[1], p[2] + tand(shear) * p[1]),
)

# On the grid the meridian section is K-orthogonal: the conduction kernel and
# the thermal boundary take the two-point form, with no mirror table at the
# axis, and no cell fits a gradient.
function _axis_two_point(energy)
    cp = _symmetric_setup(_meridian(); symmetry = (), energy_state = energy)
    k = find_kernel(ConductionKernel, cp.def.kernels)
    @test k isa ConductionKernel{TwoPoint{Nothing},true,Nothing,Nothing}
    @test find_kernel(ThermalBoundaryKernel, cp.def.kernels).frames isa TwoPoint{Nothing}
    _residual(cp)
    s = gradient_support(k, cp.ws.derived, cp.def.setup.topology)
    @test s.cells == 0 && isnan(s.worst)
end

@testset "a meridian section on a grid conducts two-point with no mirror table at the axis: $(energy) form" for energy in
                                                                                                                (
    :temperature,
    :enthalpy,
)
    _axis_two_point(energy)
end

# The axis is a symmetry line: off K-orthogonality (the section's rows sheared
# by 0.5°), each axis cell's fit takes the mirror datum, `e_r e_rᵀ` with no
# right-hand side, on top of its neighbours' data; the other cells' fits are
# those of a kernel without the table.
function _axis_datum(energy)
    cp = _symmetric_setup(_meridian(; shear = 0.5); symmetry = (), energy_state = energy)
    kw = find_kernel(ConductionKernel, cp.def.kernels)
    @test !(kw isa ConductionKernel{<:TwoPoint})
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

@testset "the mirror datum at the axis of a meridian section sheared by 0.5°: e_r e_rᵀ in an axis cell's normal matrix, $(energy) form" for energy in
                                                                                                                                            (
    :temperature,
    :enthalpy,
)
    _axis_datum(energy)
end

# The mirror image of an axis cell has the cell's own conductivities only
# where the radial direction is a principal direction of the material's frame
# at the axis faces. With the conductivities (4, 1, 1) along the axes, a frame
# turned by 30° about the azimuth in the axis column (`K_rz ≠ 0` there) is
# refused at the first axis face, by name. The grain along r is accepted: on
# the grid in the two-point form, with no mirror table; on the section whose
# rows are sheared by 0.5° with the frames and the axis faces' mirror table.
# So is the frame turned only at the faces off the axis column, with the
# frames and the mirror table.
function _axis_frames(energy)
    rz = _meridian()
    k = PerAxis(4.0, 1.0, 1.0)
    aligned = grain_along(1; radial = 2)
    turned = _rot3(π / 6, 0.0)
    @test physical_tensor([4.0, 1.0, 1.0], turned)[1, 2] != 0
    axis = sort(axis_faces(rz.topology))
    caught = @test_throws ArgumentError _symmetric_setup(
        rz;
        k,
        orientation = x -> x[1] < 0.3 ? turned : aligned(x),
        symmetry = (),
        energy_state = energy,
    )
    @test occursin(
        "the face $(first(axis)) of :axis takes the mirror datum, but its normal is not a " *
        "principal direction of the material's frame there",
        sprint(showerror, caught.value),
    )
    grid =
        _symmetric_setup(rz; k, orientation = aligned, symmetry = (), energy_state = energy)
    @test _two_point_framed(grid)
    sheared = _meridian(; shear = 0.5)
    for (mesh, orientation) in
        ((sheared, aligned), (rz, x -> x[1] < 0.3 ? aligned(x) : turned))
        cp = _symmetric_setup(mesh; k, orientation, symmetry = (), energy_state = energy)
        @test _holds_face_frames(cp)
        @test findall(find_kernel(ConductionKernel, cp.def.kernels).mirror) ==
              sort(axis_faces(mesh.topology))
    end
end

@testset "axis cells refuse a frame whose radial direction is not principal at the axis faces, $(energy) form" for energy in
                                                                                                                   (
    :temperature,
    :enthalpy,
)
    _axis_frames(energy)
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

# A frame turned about the azimuth, in the (r, z) plane, by
# θ(r, z) = 0.5 sin(πz/H) min(1, r/r₀), r₀ the width of the axis column: odd
# in z and zero on the mid-plane and on the axis, so that the full section's
# frames are mirror images across the mid-plane, the normals of the
# mid-plane's and the axis's faces are principal directions, and the in-plane
# tensors carry cross terms off both.
_meridian_turning(x) = _rot3(0.5 * sin(π * x[2] / _RH) * min(1.0, x[1] / (_RR / _RNR)), 0.0)

# The ends under a flux that varies with r and not with z; the outer side
# convective (`_mirror_side`).
_meridian_flux() =
    RadiativeFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.3 * (x[1] / _RR)^2))) +
    RadiativeBC(T_inf = 300.0)

# A fixed deck of the charring solid conducting per axis under the frame
# turned about the azimuth, on the nodes `_RADII` × `zs` under the conditions
# `thermal`, its temperature even in z.
_meridian_problem(zs, thermal; symmetry = ()) = PyrolysisProblem(
    mesh = box_mesh(
        _RADII,
        zs;
        transform = _meridian_mirrored,
        coordinates = Cylindrical(),
        fixed = true,
    ),
    material = _charring_axes(),
    bc_set = BoundaryConditionSet(; thermal, symmetry),
    T_initial = x -> 600.0 + 3e6 * x[2]^2 + 2e4 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, 1.0),
    orientation = _meridian_turning,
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
)
_meridian_full(energy) = setup(
    _meridian_problem(
        _FULL_Z,
        (bottom = _meridian_flux(), top = _meridian_flux(), right = _mirror_side()),
    );
    energy_state = energy,
)

function _meridian_half_against_full(energy)
    half, full = _meridian_half(energy), _meridian_full(energy)
    th, tf = half.def.setup.topology, full.def.setup.topology
    @test _holds_face_frames(half)
    @test _holds_face_frames(full)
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
    @test _holds_face_frames(plain)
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

@testset "a half meridian section beside its symmetry plane has the full section's rows under a frame turned about the azimuth: $(energy) form" for energy in
                                                                                                                                                    (
    :temperature,
    :enthalpy,
)
    _meridian_half_against_full(energy)
end

@testset "under a frame turned about the azimuth the half meridian section with its plane merely adiabatic differs from the full section: $(energy) form" for energy in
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

# The field T = 600 + b·x on the waved meridian section of a solid of
# conductivity `k` (a number, or a `PerAxis` under `orientation`) whose tensor
# in the section is `K`, uniform, set up in the form `energy` (the axis cells
# take the mirror datum): the largest error of the interior faces' conducted
# flux per unit area against the exact −n·(K b), over the largest exact one,
# at the faces whose cells `pair(o, nb)` selects; the largest error of the
# gradient against `b` over |b| in the cells `cell(i)` selects, and in the
# others.
function _meridian_linear_errors(
    k,
    orientation,
    K,
    b,
    energy;
    pair = (o, nb) -> true,
    cell = i -> true,
)
    cp = _interface_setup(
        _waved_meridian();
        k,
        orientation,
        T = x -> 600.0 + dot(b, x),
        thermal = (;),
        energy,
    )
    @test _holds_face_frames(cp) == (orientation !== nothing)
    _, c = _residual(cp)
    topo = cp.def.setup.topology
    g = cp.ws.derived.geometry
    flux, scale = 0.0, 0.0
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        nb == 0 && continue
        exact = -dot(g.face_normal[f], K * b)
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
function _meridian_linear(k, orientation, K, energy)
    even = _meridian_linear_errors(k, orientation, K, SVector(0.0, -200.0), energy)
    @test even.flux < 1e-12
    @test even.gradient < 1e-12
    axis = _axis_column()
    @test length(axis) == 4
    off = i -> !(i in axis)
    e = _meridian_linear_errors(
        k,
        orientation,
        K,
        SVector(300.0, -200.0),
        energy;
        pair = (o, nb) -> off(o) && off(nb),
        cell = off,
    )
    @test e.flux < 1e-12
    @test e.gradient < 1e-12
    @test e.others > 1e-6
    return even, e
end

@testset "linear fields on a waved meridian section with axis cells: exact fluxes under $(name), $(energy) form" for (
        name,
        k,
        orientation,
        K,
    ) in (
        ("an isotropic conductivity of 2 W/(m·K)", 2.0, nothing, SMatrix{2,2}(2.0I)),
        (
            "the conductivities (8, 2, 2) along grain_along(1; radial = 2)",
            PerAxis(8.0, 2.0, 2.0),
            grain_along(1; radial = 2),
            SMatrix{2,2}(Diagonal(SVector(8.0, 2.0))),
        ),
    ),
    energy in (:temperature, :enthalpy)

    even, varying = _meridian_linear(k, orientation, K, energy)
    @info "linear fields on a waved meridian section under $(name), $(energy) form" even.flux even.gradient varying.flux varying.gradient varying.others
end

# ============================================================================
# The meridian section: a steady manufactured solution
# ============================================================================

# T = 300 + 100 cos(πr/2) sin(πz) on the meridian section [0, 1]² of a
# cylinder, even in r and 300 K on its outer side and its ends, under the
# conductivity tensor k A, A = diag(A_rr, A_zz) (k A_rr along r, k A_zz along
# z), with the planar manufactured solution's ρ, c and k: the source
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
# steady state on n × n cells, held at 300 K on every face but the axis's, in
# the form `energy`, the solid of conductivity `k` (a number, or a `PerAxis`
# under `orientation`) whose tensor in the section is k A.
function _meridian_mms_error(n, k, orientation, A, energy)
    s = SolidComponent(:s, ρ = PLANAR_MMS_ρ, c = PLANAR_MMS_c, k = k)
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
        orientation = orientation,
    )
    cp = setup(
        problem;
        energy_state = energy,
        sources = VolumetricSources(nothing, _meridian_mms_source(A)),
    )
    @test _holds_face_frames(cp) == (orientation !== nothing)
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

function _meridian_mms(name, k, orientation, A, energy)
    sizes = (8, 16, 32, 64)
    errors = [_meridian_mms_error(n, k, orientation, A, energy) for n in sizes]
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
        k,
        orientation,
        A,
    ) in (
        ("an isotropic conductivity", PLANAR_MMS_k, nothing, SMatrix{2,2}(1.0I)),
        (
            "the conductivities (4000, 1000, 1000) along grain_along(1; radial = 2)",
            PerAxis(4000.0, 1000.0, 1000.0),
            grain_along(1; radial = 2),
            SMatrix{2,2}(Diagonal(SVector(4.0, 1.0))),
        ),
    ),
    energy in (:temperature, :enthalpy)

    _meridian_mms(name, k, orientation, A, energy)
end

# ============================================================================
# The meridian section: containment and allocations
# ============================================================================

# The full meridian section of the half-domain comparison: axis cells, the
# charring solid conducting per axis under the frame turned about the azimuth
# (aligned at the axis faces, turned elsewhere).
function _meridian_containment(energy)
    cp = _meridian_full(energy)
    @test _holds_face_frames(cp)
    for (name, u) in pairs(_mirror_states(cp))
        @testset "$name" begin
            _contained(cp, u)
        end
    end
end

function _meridian_allocations(energy)
    cp = _meridian_full(energy)
    @test _holds_face_frames(cp)
    r, j = _allocations(cp)
    @test r == 0
    @test j == 0
end

@testset "containment on a meridian section with axis cells under a frame turned about the azimuth: $(energy) form" for energy in
                                                                                                                        (
    :temperature,
    :enthalpy,
)
    _meridian_containment(energy)
end

@testset "no allocations on a meridian section with axis cells under a frame turned about the azimuth: $(energy) form" for energy in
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

# The annulus of n × 6n cells, each ring of nodes turned about the centre by
# `twist` sin(πs) [rad]: both circles keep their nodes and every chord stays a
# chord of its circle, while the sides between the rings leave the radial
# lines, so that the mesh is not K-orthogonal under rings about the centre
# where `twist` is not zero.
function _annulus(n; twist = 0.0)
    radii = range(_ANNULUS_RI, _ANNULUS_RO; length = n + 1)
    mesh = annulus_mesh(radii, 6n; fixed = true)
    twist == 0 && return mesh
    across(m) = (radii[mod1(m, n + 1)] - _ANNULUS_RI) / (_ANNULUS_RO - _ANNULUS_RI)
    return cell_mesh(
        [_rot(twist * sinpi(across(m))) * x for (m, x) in enumerate(mesh.positions)],
        [mesh.topology.cells[i].nodes for i = 1:n_cells(mesh.topology)];
        tag = (i, k, s) -> s == 0 ? :inner : :outer,
        fixed = true,
    )
end

# The cell-temperature L² and L∞ errors of the steady state on the annulus of
# n × 6n cells turned by `twist`, the exact field held at the face centres of
# both circles (a chord's centre lies inside its circle), in the form
# `energy`, the solid of conductivity `k` (a number, or a `PerAxis` under
# `orientation`) whose tensor in the plane is k K, K = a_r r̂r̂ᵀ + a_t θ̂θ̂ᵀ at
# the face centres. The conduction kernel holds the frames under an
# orientation, in the two-point form on the annulus whose sides are radial
# and with its fits on the turned one.
function _annulus_mms_error(n, k, orientation, a_r, a_t, twist, energy)
    s = SolidComponent(:s, ρ = PLANAR_MMS_ρ, c = PLANAR_MMS_c, k = k)
    held = DirichletThermalBC(AtFace((x, t) -> _annulus_mms_T(x)))
    problem = PyrolysisProblem(
        mesh = _annulus(n; twist),
        material = Material(name = :conductor, components = (s,), reactions = ()),
        bc_set = BoundaryConditionSet(thermal = (inner = held, outer = held)),
        T_initial = x -> 300.0,
        ξ_initial = [x -> PLANAR_MMS_ρ],
        tspan = (0.0, 1.0),
        orientation = orientation,
    )
    cp = setup(
        problem;
        energy_state = energy,
        sources = VolumetricSources(nothing, _annulus_mms_source(a_r, a_t)),
    )
    A = orientation === nothing ? Nothing : FaceFrames
    @test find_kernel(ConductionKernel, cp.def.kernels) isa
          (twist == 0 ? ConductionKernel{<:TwoPoint{<:A}} : ConductionKernel{<:A})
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

function _annulus_mms(name, k, orientation, a_r, a_t, twist, energy)
    sizes = (8, 16, 32, 64)
    errors = [_annulus_mms_error(n, k, orientation, a_r, a_t, twist, energy) for n in sizes]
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
        k,
        orientation,
        a_r,
        a_t,
        twist,
    ) in (
        ("an isotropic conductivity", PLANAR_MMS_k, nothing, 1.0, 1.0, 0.0),
        (
            "rings about the centre, the conductivities (1000, 10000, 1000) along the grain, radially and along the rings",
            PerAxis(1000.0, 10000.0, 1000.0),
            rings_about((0.0, 0.0)),
            10.0,
            1.0,
            0.0,
        ),
        (
            "rings about the centre, the conductivities (1000, 10000, 1000) along the grain, radially and along the rings, the rings of nodes turned by 0.01 sin(πs)",
            PerAxis(1000.0, 10000.0, 1000.0),
            rings_about((0.0, 0.0)),
            10.0,
            1.0,
            0.01,
        ),
    ),
    energy in (:temperature, :enthalpy)

    _annulus_mms(name, k, orientation, a_r, a_t, twist, energy)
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

# Sector cell (i, j) under the k-th element: the annulus cell (i, 5k + j) for
# even k and (i, 5k + 6 − j) for odd k, so the annulus cell (i, j) for k = 0.
_image_cell(i, j, k) = i + (k * _PNS + (iseven(k) ? j : _PNS + 1 - j) - 1) * _PNR

# Each sector cell's six images, the k-th at entry k + 1.
const _SECTOR_IMAGES =
    [ntuple(m -> _image_cell(i, j, m - 1), 6) for j = 1:_PNS for i = 1:_PNR]

@testset "the sector's cells and their images under the hexagon's group are every cell of the annulus once" begin
    annulus = annulus_mesh(_POLAR_R, 6 * _PNS)
    @test sort(reduce(vcat, collect.(_SECTOR_IMAGES))) == 1:n_cells(annulus.topology)
end

# ============================================================================
# The meridian section: a moving mesh from the axis
# ============================================================================

# The full meridian section of the half-domain comparison, moving, from the
# axis, isotropic (an orientation needs a fixed mesh): the charring solid
# under the potential closure with its ends slip walls in z (the axis nodes'
# radial component held by setup), or a solid of conductivity k(T) under a
# prescribed node velocity, where the relative-flux kernel floors its face
# areas; the ends under the flux. One residual and one colored Jacobian
# allocate nothing.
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
            use_ale = true,
            closure = :potential,
            slip = (:bottom => 2, :top => 2),
        )
        @test cp.def.closure isa Pyrolysis.Closures.PotentialClosure
    else
        w = (x, t) -> SVector(-0.2 * x[1] * (1 + sin(3t)), -0.3 * x[2] * cos(2t))
        cp = _interface_setup(
            mesh;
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

# ============================================================================
# The material's frame at the faces
# ============================================================================

using Random: MersenneTwister

# One solid of per-axis conductivity `k` on `mesh` (built `fixed = true`) at
# the cell temperatures `T(center)` under `orientation`, assembled by hand as
# `setup` assembles it: the derived state on the material along its first
# axis; the table of the frames' in-plane rows at the face centres of the
# reference geometry beside the material along each axis; the conduction
# kernel holding the table after one pass into a buffer with the rows of the
# conductivities along the axes; and the thermal boundary kernel, adiabatic on
# every tag, sharing the table.
function _frame_conduction(mesh, T, k::PerAxis, orientation)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = k)
    given = Material(name = :solid, components = (s,), reactions = ())
    material = along_axis(given, 1)
    topo = mesh.topology
    D = length(first(mesh.positions))
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, reduce(vcat, mesh.positions), 1.0, topo)
    n = n_cells(topo)
    m0 = reshape(1000.0 .* g0.cell_volume, 1, n)
    reference = CellReference(mesh, m0, material; reltol = 1e-6, threshold = 1e-2)
    state_setup = StateSetup(topo, material, reference, nothing)
    layout = StateLayout(1, topo, TemperatureState())
    T0 = [T(g0.cell_center[i]) for i = 1:n]
    ds = DerivedState{Float64}(layout, state_setup, copy(T0))
    u = zeros(state_length(layout))
    for i = 1:n
        u[mass_index(layout, i, 1)] = m0[1, i]
        u[energy_index(layout, i)] = T0[i]
    end
    derive!(ds, u, layout, state_setup)
    frame = [
        SMatrix{D,3,Float64,3 * D}(
            Pyrolysis.Problem.material_frame(orientation, g0.face_center[f])[SOneTo(D), :],
        ) for f = 1:n_faces(topo)
    ]
    table = FaceFrames(frame, ntuple(a -> along_axis(given, a), 3))
    kernel = with_frames(ConductionKernel(topo, g0), table)
    c = Contributions{Float64}(1, 0, n, n_faces(topo), n_nodes(topo), D; axis_rows = 3)
    reset!(c)
    contribute!(c, kernel, ds, topo, material, 0.0)
    tags = boundary_tags(topo)
    bc_set = BoundaryConditionSet(
        thermal = NamedTuple{Tuple(tags)}(Tuple(AdiabaticBC() for _ in tags)),
    )
    boundary = ThermalBoundaryKernel(topo, g0, bc_set; frames = table)
    return (; material, topo, ds, c, kernel, boundary, g = ds.geometry)
end

# The field T = 600 + g·x under the uniform frame `Q` with the conductivities
# `k` along its axes, `K` the in-plane tensor they make: the largest
# difference of every interior face flux, and of every boundary face's flux
# under a temperature held at the field's value there, from −n·K g, relative
# to the largest of these fluxes; and of every cell's gradient from g,
# relative to |g|.
function _frame_linear_errors(mesh, k, Q, K, g)
    T(x) = 600.0 + dot(g, x)
    r = _frame_conduction(mesh, T, PerAxis(k...), Q)
    (; topo, ds, c) = r
    geometry = r.g
    exact(f) = -dot(geometry.face_normal[f], K * g)
    scale = maximum(f -> abs(exact(f)), 1:n_faces(topo))
    interior, held, gradient = 0.0, 0.0, 0.0
    for f = 1:n_faces(topo)
        if topo.faces[f].cells[2] == 0
            bc = DirichletThermalBC(T(geometry.face_center[f]))
            q, _ = boundary_energy_flux(bc, f, r.boundary, c, ds, topo, r.material, 0.0)
            held = max(held, abs(q - exact(f)))
        else
            interior = max(interior, abs(c.F_energy[f] - exact(f)))
        end
    end
    for i = 1:n_cells(topo)
        gradient = max(gradient, norm(cell_gradient(c, Val(length(g)), i) - g))
    end
    return (interior = interior / scale, held = held / scale, gradient = gradient / norm(g))
end

# The sheared and the distorted quadrilateral meshes of the linear-field
# testsets, fixed.
_frame_quadrilaterals() = (
    (
        "a sheared quadrilateral mesh",
        box_mesh(0:0.25:1.0, 0:0.2:1.0; transform = _shear, fixed = true),
    ),
    (
        "a distorted quadrilateral mesh",
        box_mesh(0:0.2:1.0, 0:0.25:1.0; transform = _wave, fixed = true),
    ),
)

# A linear field's differences at round-off.
function _frame_round_off(e)
    @test e.interior <= 1e-12
    @test e.held <= 1e-12
    @test e.gradient <= 1e-12
end

const _frame_gradient = SVector(300.0, -200.0)

# The frame turned by a quarter turn about the unresolved direction: the
# conductivities (4k, k, k) are k diag(1, 4) in the plane.
function _frame_quarter_turn(mesh)
    k = 2.0
    Q = @SMatrix [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 1.0]
    K = k * SMatrix{2,2}(Diagonal(SVector(1.0, 4.0)))
    e = _frame_linear_errors(mesh, (4k, k, k), Q, K, _frame_gradient)
    _frame_round_off(e)
    return e
end

# The reference fibre at 45° convected by the stretch F = diag(2, 1, 1): the
# fibre turns to atan(1/2), and the conductivities (4k, k, k) along the
# convected frame are k [3.4 1.2; 1.2 1.6] in the plane, of principal values
# 4k and k.
function _frame_stretched(mesh)
    k = 2.0
    reference = [1 -1 0; 1 1 0; 0 0 sqrt(2)] / sqrt(2)
    Q = material_axes(Matrix(Diagonal([2.0, 1.0, 1.0])), reference)
    @test atan(Q[2, 1], Q[1, 1]) ≈ atan(1 / 2) atol = 1e-14
    K = k * @SMatrix [3.4 1.2; 1.2 1.6]
    @test eigvals(Symmetric(Matrix(K))) ≈ [k, 4k] atol = 1e-14
    e = _frame_linear_errors(mesh, (4k, k, k), Q, K, _frame_gradient)
    _frame_round_off(e)
    return e
end

# The reference axes at 135° and 45°, the priority swapped, convected by the
# same stretch: the first axis is (−2, 1)/√5, the second (1, 2)/√5, and the
# conductivities (k, 4k, k) are k [1.6 1.2; 1.2 3.4] in the plane.
function _frame_perpendicular_pair(mesh)
    k = 2.0
    reference = [1 -1 0; 1 1 0; 0 0 sqrt(2)] / sqrt(2)
    Q = material_axes(Matrix(Diagonal([2.0, 1.0, 1.0])), reference[:, [2, 1, 3]])
    @test Q[:, 1] ≈ [-2, 1, 0] / sqrt(5) atol = 1e-14
    @test Q[:, 2] ≈ [1, 2, 0] / sqrt(5) atol = 1e-14
    K = k * @SMatrix [1.6 1.2; 1.2 3.4]
    e = _frame_linear_errors(mesh, (k, 4k, k), Q, K, _frame_gradient)
    _frame_round_off(e)
    return e
end

# Twenty seeded rotations in three dimensions, the grain leaving the plane,
# with three distinct conductivities (4k, k, 2.5k), so that no exchange of two
# axes passes: the oracle is the in-plane block of `physical_tensor`.
function _frame_rotations(mesh)
    k = 2.0
    rng = MersenneTwister(20261211)
    worst = (interior = 0.0, held = 0.0, gradient = 0.0)
    for _ = 1:20
        Q = Matrix(qr(randn(rng, 3, 3)).Q)
        K = physical_tensor([4k, k, 2.5k], Q)[SOneTo(2), SOneTo(2)]
        e = _frame_linear_errors(mesh, (4k, k, 2.5k), Q, K, _frame_gradient)
        worst = map(max, worst, e)
    end
    _frame_round_off(worst)
    return worst
end

@testset "linear fields under a frame: exact fluxes and gradients with $(label) on $(name)" for (
        label,
        check,
    ) in (
        ("the frame turned by a quarter turn", _frame_quarter_turn),
        ("a fibre convected by a stretch", _frame_stretched),
        ("the perpendicular pair, the priority swapped", _frame_perpendicular_pair),
        ("twenty rotations in three dimensions", _frame_rotations),
    ),
    (name, mesh) in _frame_quadrilaterals()

    e = check(mesh)
    @info "linear field under $(label) on $(name)" e.interior e.held e.gradient
end

# The problem of one solid of per-axis conductivity `k` on `mesh` under
# `orientation`, every side held at the field `T`, prepared in the form
# `energy` (its kernels holding the table of frames) and its residual
# evaluated once at the start.
function _frame_prepared(mesh, k::PerAxis, orientation, T, energy)
    tags = Tuple(boundary_tags(mesh.topology))
    held = DirichletThermalBC(AtFace((x, t) -> T(x)))
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = k)
    problem = PyrolysisProblem(;
        mesh,
        material = Material(name = :solid, components = (s,), reactions = ()),
        orientation,
        bc_set = BoundaryConditionSet(thermal = NamedTuple{tags}(map(_ -> held, tags))),
        T_initial = T,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(problem; energy_state = energy)
    @test typeof(find_kernel(ConductionKernel, cp.def.kernels)).parameters[1] <: FaceFrames
    residual!(similar(cp.u0), cp.u0, cp.def, 0.0, cp.ws)
    return cp
end

# The largest difference of every interior face flux, and of every boundary
# face's flux, of the prepared problem `cp` from −n·K(x_f) g, the flux of the
# field of gradient `g` under the tensor `K` at the face centre, relative to
# the largest of these fluxes. At a boundary face both the residual's outward
# flux and the conducted flux the outputs read, under the face's condition
# bound there, are compared.
function _frame_face_errors(cp, K, g)
    ds, c = cp.ws.derived, cp.ws.contributions
    topo = cp.def.setup.topology
    boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    geometry = ds.geometry
    interior, held, scale = 0.0, 0.0, 0.0
    for f = 1:n_faces(topo)
        exact = -dot(geometry.face_normal[f], K(geometry.face_center[f]) * g)
        scale = max(scale, abs(exact))
        if topo.faces[f].cells[2] == 0
            bc = boundary_condition(boundary, topo.faces[f].tag)
            bound = bound_condition(boundary, bc, ds, f, 0.0)
            output = conducted_flux(boundary, bound, c, ds, topo, f)
            held = max(held, abs(c.F_energy[f] - exact), abs(exact + output))
        else
            interior = max(interior, abs(c.F_energy[f] - exact))
        end
    end
    return (interior = interior / scale, held = held / scale)
end

_frame_hexahedral_shear(x) = SVector(x[1] + 0.2x[3], x[2] - 0.1x[1], x[3] + 0.15x[2])

# A box of hexahedra sheared in every direction under the frame R_y R_z, no
# axis along a coordinate direction, with three distinct conductivities and a
# gradient with no zero component; K = Q diag(k) Qᵀ.
function _frame_hexahedra(energy)
    Q =
        (@SMatrix [0.6 0.0 -0.8; 0.0 1.0 0.0; 0.8 0.0 0.6]) *
        (@SMatrix [0.8 -0.6 0.0; 0.6 0.8 0.0; 0.0 0.0 1.0])
    k = SVector(0.3, 0.8, 1.6)
    K = Q * Diagonal(k) * Q'
    g = SVector(30.0, -20.0, 45.0)
    mesh = box_mesh(0:0.25:1.0, 0:0.2:1.0, 0:0.2:1.0; transform = _frame_hexahedral_shear)
    cp = _frame_prepared(mesh, PerAxis(k...), Q, x -> 450.0 + dot(g, x), energy)
    e = _frame_face_errors(cp, x -> K, g)
    @test e.interior <= 1e-12
    @test e.held <= 1e-12
    return e
end

@testset "a linear field on sheared hexahedra under a frame off every coordinate direction: exact fluxes through setup, $(energy) form" for energy in
                                                                                                                                            (
    :temperature,
    :enthalpy,
)
    e = _frame_hexahedra(energy)
    @info "sheared hexahedra under R_y R_z, $(energy) form" e.interior e.held
end

# Rings about a pith outside the meshes of the test, the grain across the
# plane, the conductivities (k, 4k, k/2): in the plane 4k along the direction
# away from the pith and k/2 along the rings, which turn from face to face.
const _frame_pith = SVector(-0.4, -0.3)
function _frame_ring_tensor(x)
    r = normalize(x - _frame_pith)
    t = SVector(-r[2], r[1])
    return 4.0 * (r * r') + 0.5 * (t * t')
end

# A linear field under the rings, through `setup`: the table, the kernels and
# the buffer are the prepared problem's after one residual, so the fluxes read
# the frame where `setup` samples it.
function _frame_at_faces(mesh, energy)
    g = SVector(300.0, -200.0)
    rings = rings_about(Tuple(_frame_pith))
    cp =
        _frame_prepared(mesh, PerAxis(1.0, 4.0, 0.5), rings, x -> 600.0 + dot(g, x), energy)
    e = _frame_face_errors(cp, _frame_ring_tensor, g)
    @test e.interior <= 1e-12
    @test e.held <= 1e-12
    return e
end

@testset "each face flux reads the frame at the face centre: $(name), $(energy) form" for (
        name,
        mesh,
    ) in (
        (
            "a distorted quadrilateral mesh",
            box_mesh(0:0.2:1.0, 0:0.25:1.0; transform = _wave),
        ),
        (
            "a sector",
            sector_mesh(range(0.2, 1.0; length = 6), range(0.0, π / 2; length = 6)),
        ),
    ),
    energy in (:temperature, :enthalpy)

    e = _frame_at_faces(mesh, energy)
    @info "rings about a pith outside $(name), $(energy) form" e.interior e.held
end

# An annulus of 8 rings of 48 cells under rings about its centre with the
# conductivities (k, 4k, k), and the field r² cos 2θ = x² − y² at the cell
# centres: on a uniform angular grid the line joining the two centres of every
# interior face is along its normal and the normal is principal, so the flux
# is the two-point flux −a_f (T_nb − T_o)/δ, a_f the harmonic mean of the
# conductivity along the normal (4k across a chord, k across a radial edge).
# The largest difference relative to the largest two-point flux.
function _frame_ring_aligned(radii)
    k = 1.0
    T(x) = 600.0 + 4e4 * (x[1]^2 - x[2]^2)
    mesh = annulus_mesh(radii, 48; fixed = true)
    r = _frame_conduction(mesh, T, PerAxis(k, 4k, k), rings_about((0.0, 0.0)))
    (; topo, ds, c) = r
    geometry = r.g
    scale, worst = 0.0, 0.0
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        nb == 0 && continue
        n, x = geometry.face_normal[f], geometry.face_center[f]
        a = abs(dot(n, x)) > norm(x) / 2 ? 4k : k
        d_o = center_to_face_distance(geometry, topo, f, o)
        d_n = center_to_face_distance(geometry, topo, f, nb)
        two_point =
            -guarded_harmonic_mean(a, a, d_o, d_n) * (ds.T[nb] - ds.T[o]) / (d_o + d_n)
        scale = max(scale, abs(two_point))
        worst = max(worst, abs(c.F_energy[f] - two_point))
    end
    @test worst <= 1e-12 * scale
    return worst / scale
end

@testset "a ring-aligned annulus is K-orthogonal: the two-point flux at every interior face, $(name) radii" for (
    name,
    radii,
) in (
    ("uniform", collect(range(0.01, 0.05; length = 9))),
    ("stretched", 0.01 .+ 0.04 .* collect(range(0.0, 1.0; length = 9)) .^ 2),
)
    cross = _frame_ring_aligned(radii)
    @info "ring-aligned annulus, $(name) radii: the flux off the two-point flux" cross
end

# One solid with the conductivities (1.2, 0.3, 0.75) along
# `grain_along(1; radial = 2)` on the box of 4 × 5 cells under `transform`:
# convective top and right sides, a held bottom, an adiabatic left side, a
# temperature that varies in both directions.
const _frame_axis_k = (1.2, 0.3, 0.75)
function _frame_boundary_problem(transform; tspan = (0.0, 1.0))
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = PerAxis(_frame_axis_k...))
    return PyrolysisProblem(;
        mesh = box_mesh(0:0.25:1.0, 0:0.2:1.0; transform),
        material = Material(name = :solid, components = (s,), reactions = ()),
        orientation = grain_along(1; radial = 2),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = ConvectiveBC(h = 10.0, T_inf = 300.0),
                right = ConvectiveBC(h = 25.0, T_inf = 900.0),
                bottom = DirichletThermalBC(600.0),
                left = AdiabaticBC(),
            ),
        ),
        T_initial = x -> 600.0 + 300.0 * x[1] - 200.0 * x[2] + 80.0 * x[1] * x[2],
        ξ_initial = [x -> 1000.0],
        tspan,
    )
end

# The problem under `transform` prepared in the form `energy`, its residual
# evaluated once: the derived state, the contributions, the topology and the
# thermal boundary kernel. The conduction kernel and the thermal boundary hold
# the frames: in the two-point form where `two_point` (the rectangle), with the
# fits and the cross part otherwise.
function _frame_boundary_prepared(transform, energy; two_point = false)
    cp = setup(_frame_boundary_problem(transform); energy_state = energy)
    if two_point
        @test _two_point_framed(cp)
    else
        @test typeof(find_kernel(ConductionKernel, cp.def.kernels)).parameters[1] <:
              FaceFrames
        @test find_kernel(ThermalBoundaryKernel, cp.def.kernels).frames isa FaceFrames
    end
    residual!(similar(cp.u0), cp.u0, cp.def, 0.0, cp.ws)
    return (
        ds = cp.ws.derived,
        c = cp.ws.contributions,
        topo = cp.def.setup.topology,
        boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels),
    )
end

# Every convective face's surface temperature T_s solves its balance with the
# boundary conductivity k_n: h (T_∞ − T_s) = k_n (T_s − T_cell)/d + t·∇T_cell,
# t = K n − k_n (x_f − x_cell)/d the cross part, K = diag(k₁, k₂) in the
# plane, relative to the larger of the two sides (within the balance's own
# tolerance, 1e-10). Read with the conductivity along the first axis, which
# the derived state holds, the balance of a face normal to the second axis
# misses by more than a tenth.
function _frame_surface_balance(b)
    (; ds, c, topo, boundary) = b
    geometry = ds.geometry
    K = SMatrix{2,2}(Diagonal(SVector(_frame_axis_k[1], _frame_axis_k[2])))
    worst, first_axis = 0.0, Inf
    for tag in (:top, :right)
        bc = boundary_condition(boundary, tag)
        for f in boundary_faces(topo, tag)
            i = topo.faces[f].cells[1]
            n = geometry.face_normal[f]
            d = center_to_face_distance(geometry, topo, f, i)
            k_n = boundary_conductivity(boundary, c, ds, topo, f)
            t = K * n - k_n * (geometry.face_center[f] - geometry.cell_center[i]) / d
            cross = dot(t, cell_gradient(c, Val(2), i))
            T_s = c.T_face[f]
            applied = bc.h * (bc.T_inf - T_s)
            conducted = k_n * (T_s - ds.T[i]) / d + cross
            worst = max(worst, abs(applied - conducted) / max(abs(applied), abs(conducted)))
            if tag === :top
                along_first = ds.k_physical[i] * (T_s - ds.T[i]) / d + cross
                first_axis = min(first_axis, abs(applied - along_first) / abs(applied))
            end
        end
    end
    @test worst <= 1e-10
    @test first_axis > 0.1
    return worst
end

# The unit square moved inside its outline, every node of the outline in its
# place: its boundary faces stay normal to the coordinate directions, its
# cells are not K-orthogonal.
_inside_outline(x) =
    SVector(x[1] + 0.04sinpi(2x[1]) * sinpi(2x[2]), x[2] + 0.04sinpi(x[2]) * sinpi(2x[1]))

# On a rectangle, in the two-point form, and on the square moved inside its
# outline, with the fits, the boundary conductivity is k₁ on the faces normal
# to the first direction and k₂ on those normal to the second, in every bit.
function _frame_boundary_rectangle(transform, energy)
    b = _frame_boundary_prepared(transform, energy; two_point = transform === identity)
    k₁, k₂, _ = _frame_axis_k
    for (tag, k) in ((:left, k₁), (:right, k₁), (:bottom, k₂), (:top, k₂))
        @test all(
            f -> boundary_conductivity(b.boundary, b.c, b.ds, b.topo, f) == k,
            boundary_faces(b.topo, tag),
        )
    end
    return _frame_surface_balance(b)
end

# On a sheared mesh it is n·K n, to round-off of k₁.
function _frame_boundary_sheared(energy)
    b = _frame_boundary_prepared(_shear, energy)
    k₁, k₂, _ = _frame_axis_k
    worst = 0.0
    for f = 1:n_faces(b.topo)
        b.topo.faces[f].cells[2] == 0 || continue
        n = b.ds.geometry.face_normal[f]
        k_n = boundary_conductivity(b.boundary, b.c, b.ds, b.topo, f)
        worst = max(worst, abs(k_n - (k₁ * n[1]^2 + k₂ * n[2]^2)) / k₁)
    end
    @test worst <= 1e-12
    return worst, _frame_surface_balance(b)
end

@testset "the boundary conductivity under grain_along(1; radial = 2) on $(name) is k₁ or k₂ in every bit, and the surface balance reads it: $(energy) form" for (
        name,
        transform,
    ) in (
        ("a rectangle", identity),
        ("a square moved inside its outline", _inside_outline),
    ),
    energy in (:temperature, :enthalpy)

    balance = _frame_boundary_rectangle(transform, energy)
    @info "$(name), $(energy) form: the convective faces' balance" balance
end

@testset "the boundary conductivity on a sheared mesh is n·K n, and the surface balance reads it: $(energy) form" for energy in
                                                                                                                      (
    :temperature,
    :enthalpy,
)
    nKn, balance = _frame_boundary_sheared(energy)
    @info "sheared mesh, $(energy) form" nKn balance
end

# A short solve on the distorted mesh, whose top faces turn: the surface
# conductivity is the area mean of n·K n over the top faces at every saved
# time.
function _frame_surface_conductivity(energy)
    sol = solve(_frame_boundary_problem(_wave; tspan = (0.0, 5.0)); energy_state = energy)
    x = sol.extras
    topo = sol.problem.mesh.topology
    geometry = MeshGeometry{Float64}(topo)
    geometry!(geometry, reduce(vcat, sol.problem.mesh.positions), 1.0, topo)
    k₁, k₂, _ = _frame_axis_k
    top = boundary_faces(topo, :top)
    area = sum(geometry.face_area[f] for f in top)
    n(f) = geometry.face_normal[f]
    mean =
        sum((k₁ * n(f)[1]^2 + k₂ * n(f)[2]^2) * geometry.face_area[f] for f in top) / area
    @test length(x.surface_conductivity) >= 2
    @test x.surface_conductivity ≈ fill(mean, length(x.surface_conductivity)) rtol = 1e-12
    return mean
end

@testset "the surface conductivity of a solve is the boundary conductivity's mean over the surface: $(energy) form" for energy in
                                                                                                                        (
    :temperature,
    :enthalpy,
)
    mean = _frame_surface_conductivity(energy)
    @info "surface conductivity, $(energy) form" mean
end

# The unit square of 32 × 32 cells, one inert solid of conductivities
# (4k, k, k) under a frame turned in the plane by `θ`, every boundary face
# held: 400 K on the middle half of the left side, 300 K elsewhere.
function _frame_square(θ)
    Q = @SMatrix [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]
    low = DirichletThermalBC(300.0)
    segment = DirichletThermalBC(AtFace((x, t) -> 0.25 < x[2] < 0.75 ? 400.0 : 300.0))
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = PerAxis(4.0, 1.0, 1.0))
    return PyrolysisProblem(
        mesh = box_mesh(range(0.0, 1.0; length = 33), range(0.0, 1.0; length = 33)),
        material = Material(name = :solid, components = (s,), reactions = ()),
        orientation = Q,
        bc_set = BoundaryConditionSet(
            thermal = (left = segment, right = low, bottom = low, top = low),
        ),
        T_initial = x -> 300.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
end

# The steady state of the square under the frame turned by `θ` (Newton on the
# energy rows, which are linear in the temperatures), and the largest
# distance by which a cell temperature leaves [300, 400] K, as a fraction of
# the range.
function _frame_excursion(θ)
    cp = setup(_frame_square(θ); energy_state = :temperature)
    layout = cp.def.layout
    rows = [energy_index(layout, i) for i = 1:n_cells(layout)]
    u = copy(cp.u0)
    du = zeros(length(u))
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 0.0, cp.ws)
    scale = maximum(abs, du[rows])
    for _ = 1:3
        jacobian!(J, cp.jacobian, u, 0.0)
        u[rows] .-= J[rows, rows] \ du[rows]
        residual!(du, u, cp.def, 0.0, cp.ws)
    end
    @test maximum(abs, du[rows]) <= 1e-10 * scale
    T = u[rows]
    return max(0.0, 300.0 - minimum(T), maximum(T) - 400.0) / 100.0
end

# The discrete maximum principle at the anisotropy ratio 4, over the frame's
# angles 0°, 5°, …, 45°: the steady temperatures leave the held range by at
# most 0.5 % of it.
function _frame_maximum_principle()
    angles = 0:5:45
    excursions = [_frame_excursion(deg2rad(a)) for a in angles]
    @info "the steady temperatures' excursion from [300, 400] K, % of the range, at $(join(angles, ", "))°" percent =
        join(100 .* excursions, ", ")
    @test all(<=(0.005), excursions)
end

@testset "the steady temperatures under a frame turned in the plane stay within the held range to 0.5 % of it" begin
    _frame_maximum_principle()
end

# ============================================================================
# The material's frames: the cells and faces of held tags
# ============================================================================

using Pyrolysis.Deactivation: element_death!

# The quarter sector r ∈ [0.2, 1] r_o, φ ∈ [0, π/2] (r_o = 5 cm) of `n` rings
# and `n` sectors under rings about the pith −0.3 r_o (1, 1)/√2 outside it:
# its conductivities (0.5, 0.8, 0.2) are 0.8 W/(m·K) away from the pith and
# 0.2 along the rings. With (ρ, φ) polar about the pith,
# T = 400 + 100 (ρ/r_o)^m cos 2φ, m = 2 √(0.2/0.8) = 1, solves ∇·(K∇T) = 0.
const _held_r_o = 0.05
const _held_pith = -0.3 * _held_r_o / sqrt(2.0) * SVector(1.0, 1.0)
_held_sector(n) = sector_mesh(
    collect(range(0.2 * _held_r_o, _held_r_o; length = n + 1)),
    collect(range(0.0, π / 2; length = n + 1)),
)
function _held_sector_T(x)
    dx, dy = x[1] - _held_pith[1], x[2] - _held_pith[2]
    return 400.0 + 100.0 * (hypot(dx, dy) / _held_r_o) * cos(2 * atan(dy, dx))
end

# The box [0, L]³ (L = 5 cm) of n³ hexahedra moved by
# x ↦ x + 0.05 L sin(πx/L) sin(πy/L) sin(πz/L) (1, −0.5, 0.75), under the frame
# Q = R_y R_z with no axis along a coordinate direction, conductivities
# (0.8, 0.2, 0.5). With S = diag(k)^(−1/2) Qᵀ and ξ = S x/L the field
# T = 400 + 5 u(ξ), u = ξ₁ξ₂ξ₃ + ξ₁³ − 3ξ₁ξ₂² + ξ₁² − ξ₃² harmonic in ξ, solves
# ∇·(K∇T) = 0.
const _held_L = 0.05
const _held_Q =
    (@SMatrix [0.6 0.0 -0.8; 0.0 1.0 0.0; 0.8 0.0 0.6]) *
    (@SMatrix [0.8 -0.6 0.0; 0.6 0.8 0.0; 0.0 0.0 1.0])
const _held_k = SVector(0.8, 0.2, 0.5)
const _held_S = Diagonal(1 ./ sqrt.(_held_k)) * _held_Q'
_held_move(x) =
    x +
    0.05 *
    _held_L *
    sinpi(x[1] / _held_L) *
    sinpi(x[2] / _held_L) *
    sinpi(x[3] / _held_L) *
    SVector(1.0, -0.5, 0.75)
function _held_box(n)
    r = collect(range(0.0, _held_L; length = n + 1))
    return box_mesh(r, r, r; transform = _held_move)
end
function _held_box_T(x)
    ξ = _held_S * SVector(x[1], x[2], x[3]) / _held_L
    return 400.0 + 5.0 * (ξ[1] * ξ[2] * ξ[3] + ξ[1]^3 - 3ξ[1] * ξ[2]^2 + ξ[1]^2 - ξ[3]^2)
end

# The largest error of the gradient the conduction kernel fits in the cells
# with a boundary face, against ∇T at their centres: every cell at the exact
# field `T` and every boundary face held at it, after one residual.
function _held_gradient_error(mesh, k, orientation, T)
    cp = _frame_prepared(mesh, k, orientation, T, :temperature)
    c, ds = cp.ws.contributions, cp.ws.derived
    topo = cp.def.setup.topology
    D = length(ds.geometry.face_center[1])
    e = 0.0
    for f = 1:n_faces(topo)
        topo.faces[f].cells[2] == 0 || continue
        i = topo.faces[f].cells[1]
        ∇T = ForwardDiff.gradient(T, ds.geometry.cell_center[i])
        e = max(e, norm(cell_gradient(c, Val(D), i) - ∇T))
    end
    return e
end

# The quadratic fit, the held temperatures among its data, makes the gradient
# of a cell beside a held face second order, where the linear fit, its data on
# one side of the cell, is first order.
function _held_gradient_orders(label, meshes, k, orientation, T)
    errors = [_held_gradient_error(mesh, k, orientation, T) for mesh in meshes]
    orders = log2.(errors[1:(end-1)] ./ errors[2:end])
    @info "the fitted gradient's largest error in the cells of held faces [K/m], $(label)" errors =
        join(errors, ", ") orders = join(orders, ", ")
    @test all(>=(1.9), orders)
end

@testset "the fitted gradient of the cells beside held faces is second order: $(label)" for (
    label,
    mesh,
    n,
    k,
    orientation,
    T,
) in (
    (
        "a quarter sector under rings about a pith outside it, 32, 64 and 128 rings",
        _held_sector,
        (32, 64, 128),
        PerAxis(0.5, 0.8, 0.2),
        rings_about(Tuple(_held_pith)),
        _held_sector_T,
    ),
    (
        "a distorted box of hexahedra under a frame off every coordinate direction, 8, 16 and 32 cells a side",
        _held_box,
        (8, 16, 32),
        PerAxis(_held_k...),
        _held_Q,
        _held_box_T,
    ),
)
    _held_gradient_orders(label, mesh.(n), k, orientation, T)
end

# A solid of conductivities (4, 1, 1) W/(m·K) under a frame turned by 30° in
# the plane on `mesh`, at T = 400 + 1000 y + 300 x K under `thermal` (the tags
# it does not name adiabatic), the cells `dead` deactivated, after one
# residual.
function _held_deck(mesh, thermal; dead = (), energy = :temperature)
    s = SolidComponent(:s, ρ = 1000.0, c = 1000.0, k = PerAxis(4.0, 1.0, 1.0))
    problem = PyrolysisProblem(;
        mesh,
        material = Material(name = :solid, components = (s,), reactions = ()),
        orientation = _turned(π / 6),
        bc_set = BoundaryConditionSet(; thermal),
        T_initial = x -> 400.0 + 1000x[2] + 300x[1],
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(problem; energy_state = energy)
    isempty(dead) || element_death!(cp.def.layout, cp.def.setup.topology, dead)
    residual!(similar(cp.u0), cp.u0, cp.def, 0.0, cp.ws)
    return cp
end

_held_column() = box_mesh([0.0, 0.01], collect(range(0.0, 0.04; length = 5)))
_held_narrow_box() = box_mesh(
    range(0.0, 0.02; length = 3),
    range(0.0, 0.02; length = 3),
    range(0.0, 0.01; length = 4),
)
_held_square() = box_mesh(range(0.0, 0.03; length = 4), range(0.0, 0.03; length = 4))

# The fitted gradients of the deck held at 500 K on `tag`, and of the same
# deck with `tag` adiabatic.
function _held_and_free_gradients(mesh, tag, dead)
    held = _held_deck(mesh, NamedTuple{(tag,)}((DirichletThermalBC(500.0),)); dead)
    free = _held_deck(mesh, NamedTuple{(tag,)}((AdiabaticBC(),)); dead)
    return held.ws.contributions.gradient, free.ws.contributions.gradient
end

# Where a cell's data do not determine a quadratic field it keeps the linear
# fit, which reads no boundary condition: the gradients of the cells `cells`
# (every cell where `nothing`) are those of the same deck with the held tag
# adiabatic, in every bit. Beside the dead centre of the 3 × 3 square, the
# middle cell of the held side keeps the linear fit; the two cells at the
# ends of that side keep their live neighbours and their quadratic fits.
@testset "a cell whose data do not determine a quadratic field keeps the linear fit: $(name)" for (
    name,
    mesh,
    tag,
    dead,
    cells,
) in (
    ("a column one cell wide held at its top", _held_column(), :top, (), nothing),
    (
        "a box of hexahedra two cells wide held at its bottom",
        _held_narrow_box(),
        :bottom,
        (),
        nothing,
    ),
    ("a cell held on its left side beside a dead cell", _held_square(), :left, (5,), [4]),
)
    held, free = _held_and_free_gradients(mesh, tag, dead)
    @test all(isfinite, held)
    columns = something(cells, axes(held, 2))
    @test held[:, columns] == free[:, columns]
end

@testset "a cell held on its side with live neighbours around it takes the quadratic fit" begin
    held, free = _held_and_free_gradients(_held_square(), :left, ())
    @test held != free
end

# The square of 3 × 3 cells held on top at 500 K, the tag whose condition the
# faces element death exposes take, its centre cell dead. The held faces of
# the top conduct the two-point flux along the normal and a cross part read
# with the tangential derivative of the held temperature, zero for a uniform
# one; the four faces the dead cell exposes conduct with the cell's fitted
# gradient; at either the conducted flux the outputs read under the bound
# condition is the residual's.
function _held_and_exposed_faces(energy)
    held = DirichletThermalBC(500.0)
    cp = _held_deck(_held_square(), (top = held,); dead = (5,), energy)
    ds, c = cp.ws.derived, cp.ws.contributions
    g = ds.geometry
    topo = cp.def.setup.topology
    boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    faces = (held = 0, exposed = 0)
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        exposed = nb != 0 && ds.active[o] != ds.active[nb]
        (exposed || topo.faces[f].tag === :top) || continue
        i, σ = ds.active[o] ? (o, 1) : (nb, -1)
        q = σ * c.F_energy[f]
        with_gradient = -conducted_flux(boundary, c, ds, topo, f)
        bound = bound_condition(boundary, held, ds, f, 0.0)
        @test -conducted_flux(boundary, bound, c, ds, topo, f) == q
        if exposed
            faces = (; faces..., exposed = faces.exposed + 1)
            @test q ≈ with_gradient rtol = 1e-14
        else
            faces = (; faces..., held = faces.held + 1)
            k_n = boundary_conductivity(boundary, c, ds, topo, f)
            d = abs(dot(g.face_center[f] - g.cell_center[i], g.face_normal[f]))
            @test q ≈ k_n * (ds.T[i] - 500.0) / d rtol = 1e-12
            @test abs(q - with_gradient) > 1e-3 * abs(q)
        end
    end
    @test faces == (held = 3, exposed = 4)
end

@testset "held faces conduct with the held temperature's derivative along them, the faces element death exposes with the cell's gradient: $(energy) form" for energy in
                                                                                                                                                              (
    :temperature,
    :enthalpy,
)
    _held_and_exposed_faces(energy)
end

# ============================================================================
# The material's frames: the mirror datum, which kernel, containment
# ============================================================================

# Wood reacting to char, the conductivities `kw` and `kc` [W/(m·K)] (each a
# law per material axis or one law).
_oriented_material(kw, kc) = Material(
    name = :wood,
    components = (
        SolidComponent(:wood, ρ = 500.0, c = 1500.0, k = kw, ε = 0.9),
        SolidComponent(:char, ρ = 150.0, c = 1100.0, k = kc, ε = 0.95),
    ),
    reactions = (Reaction(:pyrolysis, 1 => 2; A = 1e10, E = 1.5e5, h = -3e5),),
)

# Distinct laws on every axis in both components, of different anisotropy,
# the first axis of the wood a law of temperature: (0.35, 0.15, 0.13) and
# (0.10, 0.07, 0.07) at 600 K.
_oriented_wood() =
    _oriented_material(PerAxis((0.20, 2.5e-4), 0.15, 0.13), PerAxis(0.10, 0.07, 0.07))

# Rings whose radial conductivity is four times the tangential one.
_oriented_ringed() =
    _oriented_material(PerAxis(0.35, 0.60, 0.15), PerAxis(0.10, 0.28, 0.07))

# The conduction kernel of a set-up deck, and whether it holds the material's
# frames.
_oriented_kernel(cp) = find_kernel(ConductionKernel, cp.def.kernels)
_oriented_holds_frames(cp) = typeof(_oriented_kernel(cp)).parameters[1] <: FaceFrames

# States of a set-up deck of the wood: its start, a mixed reacting profile
# whose temperature varies from cell to cell, a hot state, negative masses and
# temperatures, and every unknown perturbed (the physical states); then trial
# states on the mixed profile: a non-positive mass in the first cell, a cell
# without conducting mass (its masses a thousandth of the mixed ones, negative)
# beside conducting cells, and a cell at 150 K, below the trial temperature
# floor.
function _oriented_states(cp)
    layout = cp.def.layout
    u0 = cp.u0
    n = n_cells(layout)
    s = cp.def.setup
    V = s.reference.volume
    value(T, m, i) = energy_state_value(energy_state(layout), s, T, m, i)
    cell(T, ξ) = begin
        u = copy(u0)
        for i = 1:n
            m = Tuple(ξ(i) .* V[i])
            for j in eachindex(m)
                u[mass_index(layout, i, j)] = m[j]
            end
            u[energy_index(layout, i)] = value(T(i), m, i)
        end
        u
    end
    mixed = cell(
        i -> 450.0 + 300.0 * i / n + 40.0 * sin(1.7i),
        i -> (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n),
    )
    nonpositive = copy(mixed)
    nonpositive[mass_index(layout, 1, 1)] *= -1e-3
    emptied = copy(mixed)
    e = max(1, n ÷ 2)
    for j = 1:n_components(layout)
        emptied[mass_index(layout, e, j)] *= -1e-3
    end
    cold = copy(mixed)
    k = max(1, n ÷ 3)
    masses = Tuple(cold[mass_index(layout, k, j)] for j = 1:n_components(layout))
    cold[energy_index(layout, k)] = value(150.0, masses, k)
    return (;
        start = copy(u0),
        mixed,
        hot = cell(i -> 950.0, i -> (300.0, 40.0)),
        negative = cell(i -> -300.0 - i, i -> (-450.0, -15.0i)),
        perturbed = u0 .* (1 .+ 0.2 .* sin.(1:length(u0))),
        nonpositive_mass = nonpositive,
        emptied_cell = emptied,
        below_trial_floor = cold,
    )
end

# The physical states of `_oriented_states`.
const _oriented_physical = (:start, :mixed, :hot, :negative, :perturbed)

# At each physical state of the half domain, the half domain's rows and the
# full domain's at the state lifted to every image of each half cell in the
# full domain (`images`, the direct image first).
function _oriented_rows(half, full, images)
    states = _oriented_states(half)
    return [
        (
            name,
            _rows_at(half, states[name]),
            _rows_at(full, _lift_mirrored(states[name], half, full; cells = images)),
        ) for name in _oriented_physical
    ]
end

# Per state of `rows` and row kind of the layouts `Lh` and `Lf`: the half
# domain's rows against the full domain's at the direct images, and the full
# domain's rows there against those at every other image, each to 1e-12 of
# the kind's scale. Returns the largest of each. (The tests sit in a function
# of the rows and layouts alone: one compiled for every deck.)
function _oriented_mirror_checks(rows, Lh, Lf, images)
    worst = (0.0, 0.0)
    for (name, dh, df) in rows
        @testset "$name" begin
            @test all(isfinite, dh)
            @test all(isfinite, df)
            for m = 2:length(first(images))
                cells = [(c[1], c[m]) for c in images]
                kinds = _mirror_kinds(dh, df, Lh, Lf; cells)
                worst = max.(worst, _mirror_check("$name, image $(m - 1)", kinds))
            end
        end
    end
    return worst
end
_oriented_mirrored_rows(half, full, images) = _oriented_mirror_checks(
    _oriented_rows(half, full, images),
    half.def.layout,
    full.def.layout,
    images,
)

# The negative control: with its symmetry faces merely adiabatic the half
# domain's cells beside them fit their gradients without the mirror datum,
# and at the start and at the mixed state some row kind of the half domain
# differs from the full domain's by more than 1e-6 of its scale.
function _oriented_control_checks(label, rows, Lh, Lf, images)
    cells = [(c[1], c[2]) for c in images]
    for (name, dh, df) in rows
        name in (:start, :mixed) || continue
        kinds = _mirror_kinds(dh, df, Lh, Lf; cells)
        gap = maximum(_relative_gap(a, b) for (_, (a, b, _)) in kinds)
        @info "$label, $(name)" gap
        @test gap > 1e-6
    end
end
_oriented_control(label, plain, full, images) = _oriented_control_checks(
    label,
    _oriented_rows(plain, full, images),
    plain.def.layout,
    full.def.layout,
    images,
)

# The waved planar half x > 0 and full domain of the half-domain comparison
# above, holding the wood under `orientation`: the top under the flux even in
# x, the outer sides convective, the bottom adiabatic, the temperature even in
# x; the half's :left a symmetry tag unless `symmetry` says otherwise.
_oriented_planar(xs, thermal, orientation; symmetry = ()) = PyrolysisProblem(
    mesh = box_mesh(xs, _MIRROR_Z; transform = _mirrored, fixed = true),
    material = _oriented_wood(),
    bc_set = BoundaryConditionSet(; thermal, symmetry),
    T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1]^2 / _MW,
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 1.0),
    orientation = orientation,
)
_oriented_planar_half(orientation, energy; symmetry = (:left,)) = setup(
    _oriented_planar(
        _HALF_X,
        (top = _mirror_flux(), right = _mirror_side()),
        orientation;
        symmetry,
    );
    energy_state = energy,
)
_oriented_planar_full(orientation, energy) = setup(
    _oriented_planar(
        _FULL_X,
        (top = _mirror_flux(), left = _mirror_side(), right = _mirror_side()),
        orientation,
    );
    energy_state = energy,
)

# A frame turned in the plane by an angle odd in x and zero on the plane
# x = 0: the full domain's frames are mirror images across the plane, and
# its in-plane tensors carry cross terms off it.
_oriented_turning(x) = _rot3(0.5 * sin(π * x[1] / _MW), 0.0)

function _oriented_planar_half_against_full(name, orientation, energy)
    half = _oriented_planar_half(orientation, energy)
    full = _oriented_planar_full(orientation, energy)
    @test _oriented_holds_frames(half)
    @test _oriented_holds_frames(full)
    @test findall(_oriented_kernel(half).mirror) ==
          sort(boundary_faces(half.def.setup.topology, :left))
    @test _oriented_kernel(full).mirror === nothing
    worst = _oriented_mirrored_rows(half, full, _CELL_IMAGES)
    @info "a half domain against the full one under $(name), $(energy) form" half_against_full =
        worst[1] full_against_its_mirror = worst[2]
end

function _oriented_planar_control(name, orientation, energy)
    plain = _oriented_planar_half(orientation, energy; symmetry = ())
    full = _oriented_planar_full(orientation, energy)
    @test _oriented_holds_frames(plain)
    @test _oriented_kernel(plain).mirror === nothing
    _oriented_control(
        "the half domain under $(name) without its symmetry tag against the full one, $(energy) form",
        plain,
        full,
        _CELL_IMAGES,
    )
end

@testset "a half domain beside its symmetry plane has the full domain's rows under the material's frames, $(name): $(energy) form" for (
        name,
        orientation,
    ) in (
        ("the grain along x", grain_along(1; radial = 2)),
        ("a frame turning in the plane", _oriented_turning),
    ),
    energy in (:temperature, :enthalpy)

    _oriented_planar_half_against_full(name, orientation, energy)
end

@testset "under the material's frames the half domain with its plane merely adiabatic differs from the full domain, $(name): $(energy) form" for (
        name,
        orientation,
    ) in (
        ("the grain along x", grain_along(1; radial = 2)),
        ("a frame turning in the plane", _oriented_turning),
    ),
    energy in (:temperature, :enthalpy)

    _oriented_planar_control(name, orientation, energy)
end

# The 60° sector and full annulus of the sector comparison above, holding the
# ringed wood under `orientation`: the outer circle under a flux of six-fold
# symmetry, the inner circle convective, the temperature radial; the sector's
# rays symmetry tags unless `symmetry` says otherwise.
_oriented_polar(mesh, orientation; symmetry = ()) = PyrolysisProblem(
    mesh = mesh,
    material = _oriented_ringed(),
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
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 1.0),
    orientation = orientation,
)
_oriented_sector(orientation, energy; symmetry = (:start, :stop)) = setup(
    _oriented_polar(
        sector_mesh(_POLAR_R, range(0.0, π / 3; length = _PNS + 1); fixed = true),
        orientation;
        symmetry,
    );
    energy_state = energy,
)
_oriented_annulus(orientation, energy) = setup(
    _oriented_polar(annulus_mesh(_POLAR_R, 6 * _PNS; fixed = true), orientation);
    energy_state = energy,
)

# The rings about the centre turned about the grain by 0.3 sin 6θ: mirror
# symmetric about every ray of the hexagon's group and not turned on them, so
# that the sector's rays keep their normals principal while the faces between
# carry cross terms (rings about the centre alone keep every face of the ring
# aligned mesh K-orthogonal: no flux would read a gradient).
function _oriented_turned_rings(x)
    Q = rings_about((0.0, 0.0))(x)
    α = 0.3 * sin(6 * _angle(x))
    r, θ = Q[:, 2], Q[:, 3]
    return hcat(Q[:, 1], cos(α) * r + sin(α) * θ, -sin(α) * r + cos(α) * θ)
end

function _oriented_sector_against_annulus(energy)
    sector = _oriented_sector(_oriented_turned_rings, energy)
    annulus = _oriented_annulus(_oriented_turned_rings, energy)
    ts = sector.def.setup.topology
    @test _oriented_holds_frames(sector)
    @test _oriented_holds_frames(annulus)
    @test findall(_oriented_kernel(sector).mirror) ==
          sort([boundary_faces(ts, :start); boundary_faces(ts, :stop)])
    @test _oriented_kernel(annulus).mirror === nothing
    worst = _oriented_mirrored_rows(sector, annulus, _SECTOR_IMAGES)
    @info "a 60° sector against the annulus under turned rings, $(energy) form" sector_against_annulus =
        worst[1] annulus_against_its_images = worst[2]
end

function _oriented_sector_control(energy)
    plain = _oriented_sector(_oriented_turned_rings, energy; symmetry = ())
    annulus = _oriented_annulus(_oriented_turned_rings, energy)
    @test _oriented_holds_frames(plain)
    @test _oriented_kernel(plain).mirror === nothing
    _oriented_control(
        "the sector without its symmetry tags against the annulus, $(energy) form",
        plain,
        annulus,
        _SECTOR_IMAGES,
    )
end

@testset "a 60° sector between symmetry rays has the full annulus's rows under turned rings: $(energy) form" for energy in
                                                                                                                 (
    :temperature,
    :enthalpy,
)
    _oriented_sector_against_annulus(energy)
end

@testset "under turned rings the sector with its rays merely adiabatic differs from the annulus: $(energy) form" for energy in
                                                                                                                     (
    :temperature,
    :enthalpy,
)
    _oriented_sector_control(energy)
end

# The waved half meridian section z < 0 from the axis and the full section of
# the meridian comparison above, holding the wood with the grain along the
# axis: the ends under a flux that varies with r, the outer side convective,
# the temperature even in z; the half's mid-plane :top a symmetry tag unless
# `symmetry` says otherwise.
_oriented_meridian(zs, thermal; symmetry = ()) = PyrolysisProblem(
    mesh = box_mesh(
        _RADII,
        zs;
        transform = _meridian_mirrored,
        coordinates = Cylindrical(),
        fixed = true,
    ),
    material = _oriented_wood(),
    bc_set = BoundaryConditionSet(; thermal, symmetry),
    T_initial = x -> 600.0 + 3e6 * x[2]^2 + 2e4 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 1.0),
    orientation = grain_along(2; radial = 1),
)
_oriented_meridian_half(energy; symmetry = (:top,)) = setup(
    _oriented_meridian(
        _HALF_Z,
        (bottom = _meridian_flux(), right = _mirror_side());
        symmetry,
    );
    energy_state = energy,
)
_oriented_meridian_full(energy) = setup(
    _oriented_meridian(
        _FULL_Z,
        (bottom = _meridian_flux(), top = _meridian_flux(), right = _mirror_side()),
    );
    energy_state = energy,
)

function _oriented_meridian_half_against_full(energy)
    half, full = _oriented_meridian_half(energy), _oriented_meridian_full(energy)
    th, tf = half.def.setup.topology, full.def.setup.topology
    @test _oriented_holds_frames(half)
    @test _oriented_holds_frames(full)
    @test findall(_oriented_kernel(half).mirror) ==
          sort([boundary_faces(th, :top); axis_faces(th)])
    @test findall(_oriented_kernel(full).mirror) == sort(axis_faces(tf))
    worst = _oriented_mirrored_rows(half, full, _RZ_CELL_IMAGES)
    @info "a half meridian section against the full one with the grain along the axis, $(energy) form" half_against_full =
        worst[1] full_against_its_mirror = worst[2]
end

function _oriented_meridian_control(energy)
    plain = _oriented_meridian_half(energy; symmetry = ())
    full = _oriented_meridian_full(energy)
    @test _oriented_holds_frames(plain)
    @test findall(_oriented_kernel(plain).mirror) ==
          sort(axis_faces(plain.def.setup.topology))
    _oriented_control(
        "the half meridian section without its symmetry tag against the full one, $(energy) form",
        plain,
        full,
        _RZ_CELL_IMAGES,
    )
end

@testset "a half meridian section beside its symmetry plane has the full section's rows with the grain along the axis: $(energy) form" for energy in
                                                                                                                                           (
    :temperature,
    :enthalpy,
)
    _oriented_meridian_half_against_full(energy)
end

@testset "with the grain along the axis the half meridian section with its plane merely adiabatic differs from the full section: $(energy) form" for energy in
                                                                                                                                                     (
    :temperature,
    :enthalpy,
)
    _oriented_meridian_control(energy)
end

# ============================================================================
# The material's frames: which kernel a problem takes
# ============================================================================

# A distorted 4 × 3 rectangle 2 cm × 1 cm of `material` under `orientation`:
# heated on top, the right side convective, the bottom under `bottom` (held
# by default), the left adiabatic; the temperature varying in both
# directions.
_oriented_inside(x) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)
_oriented_heated() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)
_oriented_quad(material, orientation; bottom = DirichletThermalBC(600.0)) =
    PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 0.02; length = 5),
            range(0.0, 0.01; length = 4);
            transform = _oriented_inside,
        ),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = _oriented_heated(), right = _mirror_side(), bottom = bottom),
        ),
        T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1] + 4e5 * x[1] * x[2],
        ξ_initial = [x -> 450.0, x -> 15.0],
        tspan = (0.0, 1.0),
        orientation = orientation,
    )

# A frame turning across the rectangle, its second and third axes tilted out
# of the plane.
_oriented_tilted(x) = _rot3(0.3 + 40.0 * x[1], 0.4)

# One law of temperature, as two function objects.
_oriented_law(T) = 0.20 + 2.5e-4 * T
_oriented_same_law(T) = 0.20 + 2.5e-4 * T

# A table of two columns, built at each call.
_oriented_table() = TableProperty((300.0, 600.0, 1200.0), (0.30, 0.42, 0.60))

# Per row kind of the layout `L`, the largest difference of `b` from `a` over
# the kind's largest entry of `a`.
function _oriented_kind_gap(L, a, b)
    n = n_cells(L)
    kinds = [[mass_index(L, i, j) for i = 1:n] for j = 1:n_components(L)]
    push!(kinds, [energy_index(L, i) for i = 1:n])
    return maximum(_relative_gap(a[r], b[r]) for r in kinds)
end

# The wood with the law `scalar` and the char with 0.1 W/(m·K), with no
# orientation: the isotropic kernel. Its rows at the physical states.
function _oriented_isotropic(scalar, energy; options...)
    reference = setup(
        _oriented_quad(_oriented_material(scalar, 0.1), nothing; options...);
        energy_state = energy,
    )
    @test _oriented_kernel(reference) isa ConductionKernel{Nothing}
    @test axis_rows(reference.def.kernels) == 0
    states = _oriented_states(reference)
    return reference, map(name -> _rows_at(reference, states[name]), _oriented_physical)
end

# A per-axis material whose three laws are the same in every component under
# a turning frame takes the isotropic kernel on the material along its first
# axis, no axis rows in its buffer, and the scalar material's rows in every
# bit at the physical states.
function _oriented_one_law(per_axis, scalar, energy)
    reference, rows = _oriented_isotropic(scalar, energy)
    cp = setup(
        _oriented_quad(
            _oriented_material(per_axis, PerAxis(0.1, 0.1, 0.1)),
            _oriented_tilted,
        );
        energy_state = energy,
    )
    @test _oriented_kernel(cp) isa ConductionKernel{Nothing}
    @test axis_rows(cp.def.kernels) == 0
    @test size(cp.ws.contributions.axis_conductivity, 1) == 0
    @test cp.u0 == reference.u0
    states = _oriented_states(reference)
    _oriented_same_rows(rows, map(name -> _rows_at(cp, states[name]), _oriented_physical))
end

# Per physical state, the rows `got` are `expected` in every bit.
function _oriented_same_rows(expected, got)
    for (state, a, b) in zip(_oriented_physical, expected, got)
        @testset "$state" begin
            @test b == a
        end
    end
end

# Laws that compute one value but are distinct objects (two functions, or an
# `Int` constant beside `Float64` ones) take the oriented kernel; the
# conductivities along the axes being equal, its rows are the isotropic
# kernel's to 1e-12 of each row kind's scale. The bottom is convective: on a
# held tag the oriented kernel fits the gradients of the tag's cells to second
# order, the held temperatures among their data, and the isotropic kernel
# does not.
function _oriented_equal_values(name, per_axis, scalar, energy)
    bottom = ConvectiveBC(h = 50.0, T_inf = 600.0)
    reference, rows = _oriented_isotropic(scalar, energy; bottom)
    cp = setup(
        _oriented_quad(
            _oriented_material(per_axis, PerAxis(0.1, 0.1, 0.1)),
            _oriented_tilted;
            bottom,
        );
        energy_state = energy,
    )
    @test _oriented_holds_frames(cp)
    @test axis_rows(cp.def.kernels) == 3
    @test size(cp.ws.contributions.axis_conductivity) == (3, n_cells(cp.def.layout))
    states = _oriented_states(reference)
    got = map(name -> _rows_at(cp, states[name]), _oriented_physical)
    worst = _oriented_close_rows(cp.def.layout, rows, got)
    @info "$(name) against the isotropic kernel, $(energy) form" worst
end

# Per physical state, the rows `got` against `expected` to 1e-12 of each row
# kind's scale in the layout `L`; returns the largest gap.
function _oriented_close_rows(L, expected, got)
    worst = 0.0
    for (state, a, b) in zip(_oriented_physical, expected, got)
        @testset "$state" begin
            gap = _oriented_kind_gap(L, a, b)
            @test gap <= 1e-12
            worst = max(worst, gap)
        end
    end
    return worst
end

# Distinct laws take the oriented kernel with three axis rows.
function _oriented_distinct_laws(energy)
    cp = setup(
        _oriented_quad(
            _oriented_material(PerAxis(1.2, 0.3, 0.75), PerAxis(0.1, 0.1, 0.1)),
            _oriented_tilted,
        );
        energy_state = energy,
    )
    @test _oriented_holds_frames(cp)
    @test axis_rows(cp.def.kernels) == 3
    @test size(cp.ws.contributions.axis_conductivity) == (3, n_cells(cp.def.layout))
    @test all(isfinite, _rows_at(cp, cp.u0))
end

@testset "a per-axis material with one law on every axis takes the isotropic kernel with the scalar material's rows, $(name): $(energy) form" for (
        name,
        per_axis,
        scalar,
    ) in (
        ("equal numbers", PerAxis(0.4, 0.4, 0.4), 0.4),
        (
            "one table built three times",
            PerAxis(_oriented_table(), _oriented_table(), _oriented_table()),
            _oriented_table(),
        ),
        (
            "one function object",
            PerAxis(_oriented_law, _oriented_law, _oriented_law),
            _oriented_law,
        ),
    ),
    energy in (:temperature, :enthalpy)

    _oriented_one_law(per_axis, scalar, energy)
end

@testset "a per-axis material of equal values under distinct law objects takes the oriented kernel with the isotropic kernel's rows, $(name): $(energy) form" for (
        name,
        per_axis,
        scalar,
    ) in (
        (
            "two function objects of one law",
            PerAxis(_oriented_law, _oriented_same_law, _oriented_law),
            _oriented_law,
        ),
        (
            "an Int constant beside Float64 ones",
            PerAxis(ConstantProperty(1), ConstantProperty(1.0), ConstantProperty(1.0)),
            1.0,
        ),
    ),
    energy in (:temperature, :enthalpy)

    _oriented_equal_values(name, per_axis, scalar, energy)
end

@testset "a per-axis material with distinct laws takes the oriented kernel: $(energy) form" for energy in
                                                                                                (
    :temperature,
    :enthalpy,
)
    _oriented_distinct_laws(energy)
end

# ============================================================================
# The material's frames: containment, allocations, types
# ============================================================================

# A uniform frame whose grain leaves the plane of a planar section and which
# is mirror-symmetric about the plane x = 0: a quarter turn about the depth
# (the grain onto z, the second axis onto −x) followed by a turn of 35° about
# x. In (x, z, depth): axis 1 (0, cos φ, sin φ), axis 2 (−1, 0, 0), axis 3
# (0, −sin φ, cos φ). The symmetry face's normal ±x is the second axis; with
# three distinct conductivities a uniform frame that keeps it principal has a
# diagonal in-plane block, so this deck carries the mixing along an axis out
# of the plane and the mirror datum, the other decks the cross terms.
function _oriented_out_of_plane(φ = 35π / 180)
    c, s = cos(φ), sin(φ)
    return SMatrix{3,3,Float64,9}(0.0, c, s, -1.0, 0.0, 0.0, 0.0, -s, c)
end

# A distorted 5 × 4 half slab 2 cm × 1 cm: :left (x = 0) a symmetry face,
# heated on top, the right side convective, the bottom held.
_oriented_half_slab() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 6),
        range(0.0, 0.01; length = 5);
        transform = _oriented_inside,
    ),
    material = _oriented_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heated(),
            right = _mirror_side(),
            bottom = DirichletThermalBC(600.0),
        ),
        symmetry = (:left,),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 2.0),
    orientation = _oriented_out_of_plane(),
)

# An annulus of 4 rings of 24 cells from 1 cm to 2 cm, the rings about a pith
# inside the hole off the centre: the outer circle heated, the inner held.
_oriented_ring_deck() = PyrolysisProblem(
    mesh = annulus_mesh(range(0.01, 0.02; length = 5), 24),
    material = _oriented_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (outer = _oriented_heated(), inner = DirichletThermalBC(650.0)),
    ),
    T_initial = x -> 600.0 + 5e3 * (x[1] + x[2]),
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 2.0),
    orientation = rings_about((0.003, -0.002)),
)

# A distorted meridian section of 4 × 8 cells from the axis, the grain along
# the axis: heated on top, the outer side convective, the bottom held.
_oriented_meridian_deck() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 9);
        transform = _oriented_inside,
        coordinates = Cylindrical(),
    ),
    material = _oriented_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heated(),
            right = _mirror_side(),
            bottom = DirichletThermalBC(600.0),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 2.0),
    orientation = grain_along(2; radial = 1),
)

# A 2 × 2 × 3 box of hexahedra under a frame turned about z by 0.4 after
# about x by 0.7: heated on top, the bottom held, :left convective, the rest
# adiabatic.
_oriented_hexahedra() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 3),
        range(0.0, 0.02; length = 3),
        range(0.0, 0.01; length = 4),
    ),
    material = _oriented_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heated(),
            bottom = DirichletThermalBC(600.0),
            left = _mirror_side(),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[3] + 3e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 2.0),
    orientation = _rot3(0.4, 0.7),
)

# The decks with the faces whose cells take the mirror datum (`nothing`: none).
const _oriented_decks = (
    (
        "a half slab under a frame out of the plane",
        _oriented_half_slab,
        topo -> sort(boundary_faces(topo, :left)),
    ),
    (
        "an annulus with rings about an off-centre pith",
        _oriented_ring_deck,
        topo -> nothing,
    ),
    (
        "a meridian section with the grain along the axis",
        _oriented_meridian_deck,
        topo -> sort(axis_faces(topo)),
    ),
    ("a box of hexahedra under a rotated frame", _oriented_hexahedra, topo -> nothing),
)

# At `u`: the residual, the dense Jacobian by AD, the colored Jacobian, and
# the dense Jacobian's entries outside the pattern.
function _oriented_jacobians(cp, u; t = 0.3)
    du = _rows_at(cp, u; t)
    Jd = dense_jacobian(cp.def, cp.ws, u, t)
    J = Matrix(jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, t))
    return du, Jd, J, missing_entries(Jd, cp.jacobian.pattern)
end

# Per state of `results`: the residual, the dense Jacobian and the colored
# one finite, no entry of the dense Jacobian outside the pattern, and the
# colored Jacobian equal to it in every bit, the sign of a zero included.
function _oriented_contained(results)
    for (name, du, Jd, J, outside) in results
        @testset "$name" begin
            @test all(isfinite, du)
            @test all(isfinite, Jd)
            @test all(isfinite, J)
            @test isempty(outside)
            @test isequal(J, Jd)
        end
    end
end

function _oriented_containment(build, energy)
    cp = setup(build(); energy_state = energy)
    states = _oriented_states(cp)
    _oriented_contained([
        (name, _oriented_jacobians(cp, states[name])...) for name in keys(states)
    ])
end

# The deck takes the oriented kernel with three axis rows in its buffer and
# the mirror faces `mirror`; at the start no gradient fit is regularized; one
# residual and one colored Jacobian allocate nothing.
function _oriented_deck_kernel(name, build, mirror, energy)
    cp = setup(build(); energy_state = energy)
    kernel = _oriented_kernel(cp)
    topo = cp.def.setup.topology
    @test _oriented_holds_frames(cp)
    @test axis_rows(cp.def.kernels) == 3
    @test size(cp.ws.contributions.axis_conductivity) == (3, n_cells(topo))
    @test (kernel.mirror === nothing ? nothing : findall(kernel.mirror)) == mirror(topo)
    _rows_at(cp, cp.u0; t = 0.0)
    support = gradient_support(kernel, cp.ws.derived, topo)
    @info "gradient fits of $(name) at the start, $(energy) form" support
    @test support.cells == 0
    @test _allocations(cp) == (0, 0)
end

@testset "under the material's frames the colored Jacobian equals the dense one in every bit at physical and trial states, $(name): $(energy) form" for (
        name,
        build,
        _,
    ) in _oriented_decks,
    energy in (:temperature, :enthalpy)

    _oriented_containment(build, energy)
end

using Pyrolysis.ColoredJacobian: color_count

# A 6 × 5 box 2 cm × 1 cm of the wood under a frame whose axes are the box's
# (the grain along x, the radial direction along y): every face is
# K-orthogonal, so the box conducts two-point at reach 1 and its cells form a
# lattice that takes the periodic tiling's five colors of cells. Heated on
# top, the right side convective, the bottom held, the left adiabatic.
_oriented_tiled_box() = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 7), range(0.0, 0.01; length = 6)),
    material = _oriented_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heated(),
            right = _mirror_side(),
            bottom = DirichletThermalBC(600.0),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 2.0),
    orientation = grain_along(1; radial = 2),
)

# The tiled box conducts two-point and its cache takes `5 c` colors, `c` the
# cells' block width, the count `color_count` gives the dense Jacobian's
# width; at each of its states the colored Jacobian is the dense one in every
# bit.
function _oriented_tiled_containment(energy)
    cp = setup(_oriented_tiled_box(); energy_state = energy)
    @test _oriented_kernel(cp) isa ConductionKernel{<:TwoPoint}
    @test cp.jacobian.n_colors == 5 * cell_width(cp.def.layout)
    @test color_count(cp.def) == cp.jacobian.n_colors
    states = _oriented_states(cp)
    _oriented_contained([
        (name, _oriented_jacobians(cp, states[name])...) for name in keys(states)
    ])
end

@testset "a box under a frame along its sides takes the tiling's colors, and its colored Jacobian equals the dense one in every bit at physical and trial states: $(energy) form" for energy in
                                                                                                                                                                                      (
    :temperature,
    :enthalpy,
)
    _oriented_tiled_containment(energy)
end

@testset "$(name) takes the oriented kernel with three axis rows, fits no gradient regularized and allocates nothing: $(energy) form" for (
        name,
        build,
        mirror,
    ) in _oriented_decks,
    energy in (:temperature, :enthalpy)

    _oriented_deck_kernel(name, build, mirror, energy)
end

# ============================================================================
# The two-point form on a K-orthogonal mesh
# ============================================================================

using Pyrolysis.ColoredJacobian: jacobian_pattern

# A 2 cm × 1 cm box of 4 × 3 cells, its columns sheared by `shear` degrees, its
# bottom a symmetry face, its top held at 600 K and its right side convective:
# the wood with one conductivity, or one per material axis under the grain
# along x.
function _form_box(; shear = 0.0, oriented = false)
    a = tand(shear)
    mesh = box_mesh(
        collect(range(0.0, 0.02; length = 5)),
        collect(range(0.0, 0.01; length = 4));
        transform = p -> SVector(p[1] + a * p[2], p[2]),
    )
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = oriented ? PerAxis(0.35, 0.12, 0.12) : 0.2,
        ε = 0.9,
        λ = 0.0,
    )
    return PyrolysisProblem(
        mesh = mesh,
        material = Material(name = :wood, components = (wood,), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = DirichletThermalBC(600.0),
                right = ConvectiveBC(h = 10.0, T_inf = 300.0),
            ),
            symmetry = (:bottom,),
        ),
        T_initial = x -> 300.0 + 2e4 * x[2],
        ξ_initial = [x -> 500.0],
        tspan = (0.0, 1.0),
        orientation = oriented ? grain_along(1; radial = 2) : nothing,
    )
end

_kernel_of(::Type{K}, cp) where {K} = find_kernel(K, cp.def.kernels)

@testset "an aligned fixed mesh conducts two-point at reach 1; a sheared one keeps its fits: $(oriented ? "per material axis" : "one conductivity")" for oriented in
                                                                                                                                                         (
    false,
    true,
)
    aligned = setup(_form_box(; oriented); use_ale = false)
    sheared = setup(_form_box(; shear = 0.5, oriented); use_ale = false)
    pattern(cp, r) = jacobian_pattern(
        cp.def.layout,
        cp.def.setup.topology;
        closure = cp.def.closure,
        reach = r,
    )
    A = oriented ? FaceFrames : Nothing
    @testset "aligned" begin
        k = _kernel_of(ConductionKernel, aligned)
        @test k isa ConductionKernel{<:TwoPoint{<:A},true,Nothing,Nothing}
        @test _kernel_of(ThermalBoundaryKernel, aligned).frames isa TwoPoint{<:A}
        oriented && @test k.frames.frames.held === nothing
        @test aligned.jacobian.pattern == pattern(aligned, 1)
        @test aligned.jacobian.pattern != pattern(aligned, 2)
        s = gradient_support(k, aligned.ws.derived, aligned.def.setup.topology)
        @test s.cells == 0 && isnan(s.worst)
        @test axis_rows(aligned.def.kernels) == (oriented ? 3 : 0)
    end
    @testset "sheared by 0.5°" begin
        k = _kernel_of(ConductionKernel, sheared)
        @test k isa ConductionKernel{<:A,true,Nothing,Vector{Bool}}
        @test count(k.mirror) == 4
        @test _kernel_of(ThermalBoundaryKernel, sheared).frames isa A
        oriented && @test k.frames.held isa HeldFaces
        @test sheared.jacobian.pattern == pattern(sheared, 2)
    end
end

@testset "a line keeps its own conduction kernel" begin
    mesh = uniform_mesh(0.01, 4)
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.2,
        ε = 0.9,
        λ = 0.0,
    )
    for use_ale in (false, true)
        cp = setup(
            PyrolysisProblem(
                mesh = mesh,
                material = Material(name = :wood, components = (wood,), reactions = ()),
                bc_set = BoundaryConditionSet(
                    thermal = (top = DirichletThermalBC(600.0), bottom = AdiabaticBC()),
                ),
                T_initial = x -> 300.0,
                ξ_initial = [x -> 500.0],
                tspan = (0.0, 1.0),
            );
            use_ale,
        )
        @test _kernel_of(ConductionKernel, cp) isa ConductionKernel{Nothing,false}
        @test _kernel_of(ThermalBoundaryKernel, cp).frames === nothing
    end
end
