using Test
using ForwardDiff
using LinearAlgebra
using Random
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Meshes: MeshGeometry

# Every node's coordinates in turn: the flat position vector of a mesh.
_flat(mesh) = reduce(vcat, mesh.positions)

function _geometry(mesh, x = _flat(mesh))
    topo = mesh.topology
    g = MeshGeometry{eltype(x)}(topo)
    geometry!(g, x, topo.cross_section, topo)
    return g
end

# The sign of face `f` in the balance of cell `i`: +1 where `i` owns it.
_σ(topo, f, i) = topo.faces[f].cells[1] == i ? 1 : -1

# Meshes whose cells are not rectangles: a uniform shear (every cell the same
# parallelogram or parallelepiped), a smooth distortion that leaves no two
# cells alike, and in 3D one displaced corner, which bends its faces.
_shear(x::SVector{2}) = SVector(x[1] + 0.3x[2], x[2])
_shear(x::SVector{3}) = SVector(x[1] + 0.3x[3], x[2] - 0.2x[3], x[3])
_wave(x::SVector{2}) =
    SVector(x[1] + 0.08sin(π * x[1]) * sin(2π * x[2]), x[2] + 0.06sin(2π * x[1]) * x[2])
_wave(x::SVector{3}) = SVector(
    x[1] + 0.08sin(π * x[1]) * sin(2π * x[3]),
    x[2] + 0.05sin(π * x[2]) * x[3],
    x[3] + 0.06sin(2π * x[1]) * x[2] * x[3],
)

_meshes_2d() = (
    box = box_mesh(0:0.25:1.0, [0.0, 0.2, 0.5, 1.0]),
    shear = box_mesh(0:0.25:1.0, 0:0.25:1.0; transform = _shear),
    wave = box_mesh(0:0.2:1.0, 0:0.25:1.0; transform = _wave),
)

function _meshes_3d()
    bent = box_mesh(0:0.5:1.0, 0:0.5:1.0, 0:0.5:1.0; transform = _shear)
    p = copy(bent.positions)
    p[14] += SVector(0.1, -0.07, 0.05)
    cells = [bent.topology.cells[i].nodes for i = 1:n_cells(bent.topology)]
    return (
        box = box_mesh(0:0.5:1.0, [0.0, 0.3, 1.0], 0:0.25:1.0),
        shear = box_mesh(0:0.5:1.0, 0:0.5:1.0, 0:0.5:1.0; transform = _shear),
        wave = box_mesh(0:0.25:1.0, 0:0.5:1.0, 0:0.25:1.0; transform = _wave),
        bent = cell_mesh(p, cells; tag = (i, k, s) -> (:a, :b, :c)[k], pinned = ()),
    )
end

@testset "box meshes: connectivity, tags and pinning" begin
    m = box_mesh(0:0.25:1.0, 0:0.5:1.0)
    topo = m.topology
    @test n_cells(topo) == 8
    @test n_nodes(topo) == 15
    @test n_faces(topo) == 5 * 2 + 4 * 3
    @test boundary_tags(topo) == [:bottom, :left, :right, :top]
    @test length.(boundary_faces.(Ref(topo), [:bottom, :left, :right, :top])) ==
          [4, 2, 2, 4]
    @test all(f -> topo.faces[f].cells[2] == 0, boundary_faces(topo, :top))
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        @test (nb == 0) == (topo.faces[f].tag !== :interior)
        nb == 0 || @test o < nb
    end
    # Every cell lists its faces as −x, +x, −y, +y and its nodes in tensor order.
    c = topo.cells[6]
    @test c.nodes == (7, 8, 12, 13)
    @test [m.positions[n] for n in c.nodes] == [SVector(0.25, 0.5), SVector(0.5, 0.5), SVector(0.25, 1.0), SVector(0.5, 1.0)]
    @test topo.pinned == [1, 2, 3, 4, 5]
    @test !is_fixed(topo)
    @test is_fixed(box_mesh(0:1.0, 0:1.0; fixed = true).topology)
    @test box_mesh(0:1.0, 0:1.0; pinned = (:left, :bottom)).topology.pinned == [1, 2, 3]
    @test box_mesh(0:1.0, 0:1.0; pinned = ()).topology.pinned == Int[]

    m3 = box_mesh(0:0.5:1.0, 0:1.0, 0:0.25:1.0)
    t3 = m3.topology
    @test (n_cells(t3), n_nodes(t3)) == (8, 3 * 2 * 5)
    @test n_faces(t3) == 3 * 1 * 4 + 2 * 2 * 4 + 2 * 1 * 5
    @test boundary_tags(t3) == [:back, :bottom, :front, :left, :right, :top]
    @test length(boundary_faces(t3, :top)) == 2
    @test length(t3.pinned) == 6

    @test_throws ArgumentError box_mesh(0:1.0, [0.0, 0.5, 0.5])
    @test_throws ArgumentError box_mesh(0:1.0, [0.0])
    @test_throws ArgumentError box_mesh(0:1.0, 0:1.0; pinned = (:side,))
    @test_throws ArgumentError box_mesh(0:1.0, 0:1.0; transform = x -> SVector(-x[1], x[2]))
    square = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 1.0), SVector(1.0, 1.0)]
    @test_throws ArgumentError cell_mesh(square, [(1, 2, 3, 3)]; tag = (i, k, s) -> :b)
    @test_throws ArgumentError cell_mesh(square, [(1, 2, 3, 5)]; tag = (i, k, s) -> :b)
    @test_throws ArgumentError cell_mesh(square, [(1, 2, 3)]; tag = (i, k, s) -> :b)
    @test_throws ArgumentError cell_mesh(
        square,
        [(1, 2, 3, 4)];
        tag = (i, k, s) -> :interior,
    )
end

@testset "normals point from owner to neighbour, out of the domain: $(D)D $name" for (
        D,
        meshes,
    ) in (
        (2, _meshes_2d()),
        (3, _meshes_3d()),
    ),
    name in keys(meshes)

    mesh = meshes[name]
    topo = mesh.topology
    g = _geometry(mesh)
    @test all(>(0), g.face_area)
    @test all(n -> norm(n) ≈ 1, g.face_normal)
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        n = g.face_normal[f]
        @test dot(g.face_center[f] - g.cell_center[o], n) > 0
        nb == 0 || @test dot(g.cell_center[nb] - g.face_center[f], n) > 0
        nb == 0 || @test cell_distance(g, topo, f) > 0
    end
end

@testset "metric invariants: $(D)D $name" for (D, meshes) in
                                              ((2, _meshes_2d()), (3, _meshes_3d())),
    name in keys(meshes)

    mesh = meshes[name]
    topo = mesh.topology
    g = _geometry(mesh)
    for i = 1:n_cells(topo)
        # Every cell closes: Σ_f σ A_f n_f = 0.
        S = sum(
            _σ(topo, f, i) * g.face_area[f] * g.face_normal[f] for f in topo.cells[i].faces
        )
        @test norm(S) <= 1e-15
        # The divergence identity over the sweep vectors against ∫ det J.
        p = ntuple(a -> mesh.positions[topo.cells[i].nodes[a]], 1 << D)
        @test g.cell_volume[i] ≈ cell_volume_quadrature(p) rtol = 1e-13
        @test g.cell_volume[i] > 0
    end
    # A face's sweep vectors sum to its area vector.
    for f = 1:n_faces(topo)
        @test sum(g.face_sweep[:, f]) ≈ g.face_area[f] * g.face_normal[f] atol = 1e-15
    end
    @test vec(sum(g.cell_node_volume; dims = 1)) ≈ g.cell_volume rtol = 1e-14
    @test all(>(0), g.cell_node_volume)

    # ∂Vᵢ/∂x_n by AD equals the sweep operator Σ_f σ s_{n,f}.
    x = _flat(mesh)
    J = ForwardDiff.jacobian(y -> _geometry(mesh, y).cell_volume, x)
    Dop = zeros(n_cells(topo), length(x))
    for i = 1:n_cells(topo), f in topo.cells[i].faces
        for (q, n) in enumerate(topo.faces[f].nodes)
            Dop[i, (D*(n-1)+1):(D*n)] .+= _σ(topo, f, i) .* g.face_sweep[q, f]
        end
    end
    @test J ≈ Dop atol = 1e-14
end

@testset "centroids and lumped volumes of affine cells" begin
    # Two unit squares side by side: a quarter of each square per corner.
    g = _geometry(box_mesh(0:1.0:2.0, 0:1.0))
    @test g.cell_node_volume ≈ fill(0.25, 4, 2)
    @test g.cell_center ≈ [SVector(0.5, 0.5), SVector(1.5, 0.5)]
    # An affine map takes centroids to centroids and scales every volume alike.
    A = @SMatrix [1.2 0.4 0.1; -0.3 0.9 0.2; 0.1 0.0 1.1]
    b = SVector(0.3, -0.1, 0.2)
    ref = box_mesh(0:0.5:1.0, 0:1.0, 0:0.5:1.0)
    map_ = box_mesh(0:0.5:1.0, 0:1.0, 0:0.5:1.0; transform = x -> A * x + b)
    g0, g1 = _geometry(ref), _geometry(map_)
    @test g1.cell_center ≈ [A * c + b for c in g0.cell_center]
    @test g1.cell_volume ≈ det(A) .* g0.cell_volume
    @test g1.cell_node_volume ≈ det(A) .* g0.cell_node_volume
    @test g1.face_center ≈ [A * c + b for c in g0.face_center]
end

@testset "dual-number positions pass through the multi-D metrics" begin
    for mesh in (_meshes_2d().wave, _meshes_3d().bent)
        f(y) =
            (g = _geometry(mesh, y); [g.cell_volume; g.face_area; vec(g.cell_node_volume)])
        J = ForwardDiff.jacobian(f, _flat(mesh))
        @test all(isfinite, J)
    end
end

@testset "1D sweep vectors and lumped volumes" begin
    x = [0.1, 0.25, 0.45, 0.7, 1.0]
    for coords in (Planar(), Cylindrical(), Spherical())
        mesh = line_mesh(x; coordinates = coords)
        topo = mesh.topology
        g = _geometry(mesh, x)
        @test all(
            g.face_sweep[1, f] == g.face_area[f] * g.face_normal[f] for f = 1:n_faces(topo)
        )
        @test vec(sum(g.cell_node_volume; dims = 1)) ≈ g.cell_volume rtol = 1e-14
        coords isa Planar &&
            @test g.cell_node_volume ≈ [g.cell_volume'; g.cell_volume'] ./ 2
    end
end

@testset "the reference length: the shortest edge at the built positions" begin
    line = line_mesh([0.0, 0.1, 0.25, 0.45, 0.5])
    @test line.topology.reference_length == 0.5 - 0.45
    @test line_mesh([1.0, 3.0, 3.5]; coordinates = Cylindrical()).topology.reference_length ==
          0.5
    @test uniform_mesh(0.01, 4).topology.reference_length ≈ 0.0025 rtol = 1e-15
    @test box_mesh(0:0.25:1.0, [0.0, 0.2, 0.5, 1.0]).topology.reference_length == 0.2
    # A sheared box: the slanted sides are longer than the horizontal ones.
    @test box_mesh(0:0.25:1.0, 0:0.5:1.0; transform = _shear).topology.reference_length ≈
          0.25 rtol = 1e-15
    # Hexahedra: the square root of the smallest face area, 0.3 × 0.25.
    hex = box_mesh(0:0.5:1.0, [0.0, 0.3, 1.0], 0:0.25:1.0)
    @test hex.topology.reference_length ≈ sqrt(0.3 * 0.25) rtol = 1e-15
    # Retagged interior faces and a moving copy of the topology keep it.
    m = box_mesh(0:0.25:1.0, [0.0, 0.2, 0.5, 1.0])
    tags = Any[nothing for _ = 1:n_faces(m.topology)]
    tags[findfirst(f -> f.cells[2] != 0, m.topology.faces)] = :seam
    @test retag_interior(m, tags).topology.reference_length == 0.2
end

# The metric of a mesh of quadrilaterals or hexahedra as the formulas state it,
# with no floor: the reference the guarded method must equal above its floors.
# Its loops carry `@inbounds` as the package's do: without them the compiler
# may contract the products differently and round a last bit apart.
function _unguarded!(g::MeshGeometry{D,T}, x, topo) where {D,T}
    M = Pyrolysis.Meshes
    @inbounds for n = 1:n_nodes(topo)
        g.node_position[n] = SVector{D,T}(ntuple(k -> x[D*(n-1)+k], Val(D)))
    end
    @inbounds for f = 1:n_faces(topo)
        p = map(n -> g.node_position[n], topo.faces[f].nodes)
        s = M._face_sweeps(p)
        S = sum(s)
        a = norm(S)
        nf = S / a
        g.face_area[f] = a
        g.face_normal[f] = nf
        c = zero(SVector{D,T})
        for q in eachindex(s)
            g.face_sweep[q, f] = s[q]
            c += dot(nf, s[q]) * p[q]
        end
        g.face_center[f] = c / a
    end
    @inbounds for i = 1:n_cells(topo)
        cell = topo.cells[i]
        V = zero(T)
        for f in cell.faces
            σ = topo.faces[f].cells[1] == i ? 1 : -1
            nodes = topo.faces[f].nodes
            for q in eachindex(nodes)
                V += σ * dot(g.node_position[nodes[q]], g.face_sweep[q, f])
            end
        end
        V /= D
        g.cell_volume[i] = V
        p = map(n -> g.node_position[n], cell.nodes)
        m = zero(SVector{D,T})
        for a in eachindex(p)
            g.cell_node_volume[a, i] = zero(T)
        end
        for ξ in M._gauss_points(Val(D))
            N, dN = M._shape(ξ)
            J = sum(p[a] * dN[a, :]' for a in eachindex(p))
            dV = det(J) / (1 << D)
            m += dV * sum(N[a] * p[a] for a in eachindex(p))
            for a in eachindex(p)
                g.cell_node_volume[a, i] += N[a] * dV
            end
        end
        g.cell_center[i] = m / V
    end
    return g
end

_bits_equal(a, b) = size(a) == size(b) && all(map(===, a, b))

# Whether two fields of dual numbers agree to a few units in the last place of the terms
# they are sums of: the values, and each partial, within `8 eps` of the largest of its
# kind in the field times `cancelled`, how far those terms exceed their sum. The last bits
# of a sum of products depend on how the compiler contracts them.
function _rounding_equal(a, b, cancelled)
    size(a) == size(b) || return false
    flat(x) = collect(Iterators.flatten(x))
    kinds(x) = (ForwardDiff.value.(x), eachrow(stack(collect ∘ ForwardDiff.partials, x))...)
    return all(zip(kinds(flat(a)), kinds(flat(b)))) do (p, q)
        maximum(abs, p .- q) <= 8eps(maximum(abs, q)) * cancelled
    end
end

@testset "above its floors the metric is the unguarded formulas', in every bit for plain numbers: $(D)D $name" for (
        D,
        meshes,
    ) in (
        (2, _meshes_2d()),
        (3, _meshes_3d()),
    ),
    name in keys(meshes)

    mesh = meshes[name]
    topo = mesh.topology
    x = _flat(mesh)
    tag = ForwardDiff.Tag{:geometry_bits,Float64}
    duals = (
        [ForwardDiff.Dual{Nothing}(v, sin(k), cos(3k)) for (k, v) in enumerate(x)],
        [ForwardDiff.Dual{tag}(v, sin(k)) for (k, v) in enumerate(x)],
        [
            ForwardDiff.Dual{tag,Float64,4}(
                v,
                ForwardDiff.Partials(ntuple(j -> sin(1.3k + j), 4)),
            ) for (k, v) in enumerate(x)
        ],
    )
    # A centre is a sum of coordinates times sweeps over an area, a volume a sum of
    # coordinates times sweeps: terms of the coordinates' size leave one of an edge's.
    cancelled = maximum(abs, x) / topo.reference_length
    for y in (x, duals...)
        g = _geometry(mesh, y)
        h = _unguarded!(MeshGeometry{eltype(y)}(topo), y, topo)
        equal(a, b) =
            eltype(y) === Float64 ? _bits_equal(a, b) : _rounding_equal(a, b, cancelled)
        for field in fieldnames(MeshGeometry)
            @test equal(getfield(g, field), getfield(h, field))
        end
    end
end

@testset "the guarded metric is continuous in value and slope across its floors' joins" begin
    # One cell h wide and 2h tall: nodes 1 (0, 0), 2 (h, 0), 3 (0, 2h), 4 (h, 2h).
    h = 0.0025
    ℓ = Pyrolysis.Meshes.LENGTH_FLOOR_FRACTION * h
    mesh = box_mesh([0.0, h], [0.0, 2h])
    topo = mesh.topology
    @test topo.reference_length == h
    x0 = _flat(mesh)
    vecof(v::Number) = [v]
    vecof(v) = collect(v)
    # The jumps of a quantity `pick(geometry(path(t)))` and of its t-derivative
    # across `tj`, each relative to its size there, at the distances δ·tj.
    function jumps(path, tj, pick)
        q = t -> vecof(pick(_geometry(mesh, path(t))))
        dq = t -> ForwardDiff.derivative(q, t)
        scale_q = norm(q(tj))
        scale_d = maximum(t -> norm(dq(t)), (tj / 4, 4tj, tj * 0.99, tj * 1.01))
        return map((1e-3, 1e-4, 1e-5)) do δ
            tp, tm = tj * (1 + δ), tj * (1 - δ)
            ok = all(isfinite, [q(tp); q(tm); dq(tp); dq(tm)])
            (δ, ok, norm(q(tp) - q(tm)) / scale_q, norm(dq(tp) - dq(tm)) / scale_d)
        end
    end
    f = findfirst(fc -> Set(fc.nodes) == Set([1, 3]), topo.faces)  # the left side
    slide = t -> (x = Vector{typeof(t)}(x0); x[6] = t; x)          # its length is t
    flatten = t -> (x = Vector{typeof(t)}(x0); x[6] = t; x[8] = t; x)  # the cell's height is t
    Vj = 2 * Pyrolysis.Meshes.LENGTH_FLOOR_FRACTION * h^2 / h       # |V| = 2φ
    checks = [
        ("face area at ℓ", slide, ℓ, g -> g.face_area[f]),
        ("face normal at ℓ", slide, ℓ, g -> g.face_normal[f]),
        ("face centre at ℓ", slide, ℓ, g -> g.face_center[f]),
        ("face area at √2ℓ", slide, sqrt(2) * ℓ, g -> g.face_area[f]),
        ("face normal at √2ℓ", slide, sqrt(2) * ℓ, g -> g.face_normal[f]),
        ("face centre at √2ℓ", slide, sqrt(2) * ℓ, g -> g.face_center[f]),
        ("cell centre at V = 2φ", flatten, Vj, g -> g.cell_center[1]),
        ("cell centre at V = −2φ", flatten, -Vj, g -> g.cell_center[1]),
    ]
    for (label, path, tj, pick) in checks
        for (δ, ok, dv, dd) in jumps(path, tj, pick)
            @test ok
            # A jump that does not fall with δ is a discontinuity of the value
            # or of its slope; a continuous, differentiable one falls like δ.
            (dv <= 20δ && dd <= 20δ + 1e-7) || @info "jump across the join" label δ dv dd
            @test dv <= 20δ
            @test dd <= 20δ + 1e-7
        end
    end
end

@testset "the cross-section measure of a mesh of quadrilaterals: $name" for (name, build) in
                                                                            (
    ("box", o -> box_mesh(0:0.25:1.0, [0.0, 0.2, 0.5, 1.0]; o...)),
    ("shear", o -> box_mesh(0:0.25:1.0, 0:0.25:1.0; transform = _shear, o...)),
    ("wave", o -> box_mesh(0:0.2:1.0, 0:0.25:1.0; transform = _wave, o...)),
)
    m1 = build((;))
    @test m1.topology.cross_section == 1.0
    g1 = _geometry(m1)
    # The keyword omitted is depth 1, in every bit.
    g = _geometry(build((; cross_section = 1.0)))
    for field in fieldnames(MeshGeometry)
        @test _bits_equal(getfield(g, field), getfield(g1, field))
    end
    for Θ in (0.25, 3.0)
        m = build((; cross_section = Θ))
        @test m.topology.cross_section == Θ
        g = _geometry(m)
        # A power of two commutes with every rounding; 3 to round-off.
        same(a, b) = Θ == 0.25 ? a == b : isapprox(a, b; rtol = 1e-15)
        @test same(g.face_area, Θ .* g1.face_area)
        @test same(g.cell_volume, Θ .* g1.cell_volume)
        @test same(g.cell_node_volume, Θ .* g1.cell_node_volume)
        @test same(g.face_sweep, Θ .* g1.face_sweep)
        @test g.face_normal == g1.face_normal
        @test g.face_center == g1.face_center
        @test g.cell_center == g1.cell_center
        @test sum(g.cell_volume) ≈ Θ * sum(g1.cell_volume) rtol = 1e-15
        # The divergence identity holds at every depth.
        topo = m.topology
        for i = 1:n_cells(topo)
            S = sum(
                _σ(topo, f, i) * g.face_area[f] * g.face_normal[f] for
                f in topo.cells[i].faces
            )
            @test norm(S) <= 1e-15 * Θ
        end
    end
end

@testset "the cross-section measure refused where it cannot hold" begin
    for bad in (0.0, -1.0, Inf, NaN)
        @test_throws "cross_section must be finite and positive" box_mesh(
            0:1.0,
            0:1.0;
            cross_section = bad,
        )
    end
    @test_throws "a mesh of hexahedra holds its own areas and volumes" box_mesh(
        0:1.0,
        0:1.0,
        0:1.0;
        cross_section = 2.0,
    )
    hex = box_mesh(0:1.0, 0:1.0, 0:1.0; cross_section = 1)
    @test hex.topology.cross_section === 1.0
    @test box_mesh(0:1.0, 0:1.0, 0:1.0).topology.cross_section === 1.0
end

# The n-point Gauss–Legendre rule on [0, 1]: its nodes by Newton's method on the
# Legendre polynomial Pₙ of t = 2x − 1, its weights 1/((1 − t²) Pₙ′(t)²).
function _gauss_legendre(n::Int)
    nodes, weights = zeros(n), zeros(n)
    for i = 1:n
        t = cos(π * (i - 0.25) / (n + 0.5))
        dp = 0.0
        for _ = 1:8
            p0, p1 = 1.0, t
            for k = 2:n
                p0, p1 = p1, ((2k - 1) * t * p1 - (k - 1) * p0) / k
            end
            dp = n * (t * p1 - p0) / (t^2 - 1)
            t -= p1 / dp
        end
        nodes[i], weights[i] = (1 + t) / 2, 1 / ((1 - t^2) * dp^2)
    end
    return nodes, weights
end

# Twelve points: exact for polynomials of degree 23 in each variable, far
# beyond every integrand of a bilinear cell of revolution.
const _GL12 = _gauss_legendre(12)

# The bilinear shape functions of the reference square at (ξ, η), corners in
# tensor order, and their derivatives along ξ and along η.
_bilinear(ξ, η) = (
    SVector((1 - ξ) * (1 - η), ξ * (1 - η), (1 - ξ) * η, ξ * η),
    SVector(η - 1, 1 - η, -η, η),
    SVector(ξ - 1, -ξ, 1 - ξ, ξ),
)

# The integrals over the meridian section of the quadrilateral with corners
# `p` in tensor order, by the 12 × 12 Gauss rule on its bilinear map: the
# section's area |Ω| = ∫ dA and centroid ∫ x dA / |Ω|, and, revolved over the
# wedge angle Θ, the volume Θ ∫ r dA and the corner volumes Θ ∫ N_a r dA.
function _section_integrals(p, Θ)
    nodes, weights = _GL12
    Ω, V = 0.0, 0.0
    m = zero(SVector{2,Float64})
    W = zero(SVector{4,Float64})
    for (ξ, wξ) in zip(nodes, weights), (η, wη) in zip(nodes, weights)
        N, Nξ, Nη = _bilinear(ξ, η)
        x = sum(N[a] * p[a] for a = 1:4)
        xξ = sum(Nξ[a] * p[a] for a = 1:4)
        xη = sum(Nη[a] * p[a] for a = 1:4)
        dA = wξ * wη * (xξ[1] * xη[2] - xξ[2] * xη[1])
        Ω += dA
        m += dA * x
        V += Θ * x[1] * dA
        W += (Θ * x[1] * dA) * N
    end
    return (; Ω, centroid = m / Ω, V, W)
end

# The sides of a quadrilateral with corners in tensor order, counter-clockwise.
const _CCW_SIDES = ((1, 2), (2, 4), (4, 3), (3, 1))

# The outward unit normal of the side joining corners `a` and `b` of the cell
# with corners `p`, from the cell's counter-clockwise order alone: the side's
# tangent turned clockwise.
function _outward_normal(p, a, b)
    i, j = _CCW_SIDES[findfirst(s -> Set(s) == Set((a, b)), _CCW_SIDES)]
    t = p[j] - p[i]
    return SVector(t[2], -t[1]) / norm(t)
end

# The sweep vectors ∫ N_q n dA of the straight side from `a` to `b`, of outward
# normal `n`, revolved over Θ (dA = Θ r ds), by the 12-point Gauss rule along
# the side: N₁ = 1 − t is the shape function of `a`, N₂ = t that of `b`.
function _side_sweeps(a, b, n, Θ)
    nodes, weights = _GL12
    s1, s2 = 0.0, 0.0
    for (t, w) in zip(nodes, weights)
        r = a[1] + t * (b[1] - a[1])
        s1 += w * (1 - t) * r
        s2 += w * t * r
    end
    L = norm(b - a)
    return (Θ * L * s1) * n, (Θ * L * s2) * n
end

_counterclockwise(p) = (p[1], p[2], p[4], p[3])

# Every turn of the counter-clockwise boundary is to the left, by a margin.
function _convex(p)
    v = _counterclockwise(p)
    return all(1:4) do k
        e1 = v[mod1(k + 1, 4)] - v[k]
        e2 = v[mod1(k + 2, 4)] - v[mod1(k + 1, 4)]
        e1[1] * e2[2] - e1[2] * e2[1] > 1e-3
    end
end

# The smallest interior angle [°].
function _smallest_angle(p)
    v = _counterclockwise(p)
    return minimum(1:4) do k
        a = v[mod1(k - 1, 4)] - v[k]
        b = v[mod1(k + 1, 4)] - v[k]
        acosd(clamp(dot(a, b) / (norm(a) * norm(b)), -1, 1))
    end
end

# A random convex quadrilateral of the half-plane r ≥ 0, corners in tensor
# order: `:generic`, a unit square with every corner moved by up to 0.3, away
# from the axis; `:skewed`, a square with corners moved by up to 0.15, then
# scaled, sheared and turned until an angle is under 35°, one time in five
# touching the axis at a corner; `:axis`, a cell whose side from corner 1 to
# corner 3 lies on the axis.
function _random_section_cell(rng, kind)
    unit = (SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 1.0), SVector(1.0, 1.0))
    while true
        if kind === :axis
            h = 0.4 + 1.6rand(rng)
            p = (
                SVector(0.0, 0.0),
                SVector(0.1 + 2rand(rng), -0.6 + 1.2rand(rng)),
                SVector(0.0, h),
                SVector(0.1 + 2rand(rng), h - 0.6 + 1.2rand(rng)),
            )
            _convex(p) && return p
        else
            skewed = kind === :skewed
            δ = skewed ? 0.15 : 0.3
            q = map(c -> c + δ * SVector(2rand(rng) - 1, 2rand(rng) - 1), unit)
            if skewed
                s = (1.5 + 2.5rand(rng)) * (rand(rng) < 0.5 ? -1 : 1)
                θ = 2π * rand(rng)
                turn = @SMatrix [cos(θ) -sin(θ); sin(θ) cos(θ)]
                shear = @SMatrix [1.0 s; 0.0 1.0]
                scale = SMatrix{2,2}(0.3 + 2rand(rng), 0.0, 0.0, 0.3 + 2rand(rng))
                q = map(c -> turn * shear * scale * c, q)
            end
            r0 = minimum(c -> c[1], q)
            shift = skewed ? (rand(rng) < 0.2 ? 0.0 : 3rand(rng)) : 0.05 + 3rand(rng)
            p = map(c -> SVector(c[1] - r0 + shift, c[2]), q)
            _convex(p) && (!skewed || _smallest_angle(p) < 35) && return p
        end
    end
end

# The metric of a one-cell meridian section with corners `p` against closed
# forms and Gauss quadrature, the derivative of its volume against the sweep
# operator, and the closed surface of its wedge.
function _check_section_cell(p, kind)
    mesh = cell_mesh(
        collect(p),
        [(1, 2, 3, 4)];
        tag = (i, k, s) -> Symbol(:side, k, s),
        coordinates = Cylindrical(),
    )
    topo = mesh.topology
    Θ = topo.cross_section
    g = _geometry(mesh)
    ref = _section_integrals(p, Θ)
    V = g.cell_volume[1]
    @test V ≈ ref.V rtol = 1e-13
    @test g.cell_node_volume[:, 1] ≈ ref.W rtol = 1e-13
    # The centre is the centroid of the section, not weighted by the radius;
    # its error is measured against the cell's size.
    @test norm(g.cell_center[1] - ref.centroid) <= 1e-13 * sqrt(ref.Ω)
    closed = zero(SVector{2,Float64})
    divergence = 0.0
    for f in topo.cells[1].faces
        σ = _σ(topo, f, 1)
        n1, n2 = topo.faces[f].nodes
        a, b = p[n1], p[n2]
        n = _outward_normal(p, n1, n2)
        # Pappus: the edge's length times the circumference of its midpoint.
        @test g.face_area[f] ≈ Θ * norm(b - a) * (a[1] + b[1]) / 2 rtol = 1e-13
        @test g.face_normal[f] ≈ n rtol = 1e-13
        @test g.face_center[f] == (a + b) / 2
        s1, s2 = _side_sweeps(a, b, n, Θ)
        @test g.face_sweep[1, f] ≈ s1 rtol = 1e-13
        @test g.face_sweep[2, f] ≈ s2 rtol = 1e-13
        closed += σ * g.face_area[f] * g.face_normal[f]
        divergence += σ * (dot(a, g.face_sweep[1, f]) + dot(b, g.face_sweep[2, f]))
    end
    # The divergence identity in three dimensions, V = (1/3) Σ σ x·s, and the
    # closed surface of the wedge: its two planar sides close the section's
    # faces, Σ σ A n = Θ |Ω| e_r.
    @test divergence / 3 ≈ V rtol = 1e-13
    @test norm(closed - Θ * ref.Ω * SVector(1.0, 0.0)) <= 1e-13 * Θ * ref.Ω
    # ∂V/∂x by AD equals the sweep operator Σ_f σ_f s_{q,f} of each node q.
    x = _flat(mesh)
    dV = ForwardDiff.gradient(y -> _geometry(mesh, y).cell_volume[1], x)
    op = zeros(length(x))
    for f in topo.cells[1].faces, (q, nd) in enumerate(topo.faces[f].nodes)
        op[(2nd-1):(2nd)] .+= _σ(topo, f, 1) .* g.face_sweep[q, f]
    end
    @test all(isfinite, dV)
    @test dV ≈ op rtol = 1e-13
    # Only a side with both corners on r = 0 is an axis face.
    @test length(axis_faces(topo)) == (kind === :axis ? 1 : 0)
    return nothing
end

function _section_cells(kind, seed)
    rng = Xoshiro(seed)
    for _ = 1:300
        _check_section_cell(_random_section_cell(rng, kind), kind)
    end
end

@testset "the metric of a meridian section against closed forms and Gauss: $kind cells" for (
    kind,
    seed,
) in (
    (:generic, 1),
    (:skewed, 2),
    (:axis, 3),
)
    _section_cells(kind, seed)
end

function _axis_faces_of_a_box()
    r, z = [0.0, 0.002, 0.005, 0.009], [0.0, 0.003, 0.004, 0.01]
    mesh = box_mesh(r, z; coordinates = Cylindrical())
    topo = mesh.topology
    Θ = topo.cross_section
    g = _geometry(mesh)
    x = _flat(mesh)
    faces = axis_faces(topo)
    @test faces == boundary_faces(topo, :axis)
    @test length(faces) == length(z) - 1
    for f in faces
        n1, n2 = topo.faces[f].nodes
        a, b = mesh.positions[n1], mesh.positions[n2]
        @test a[1] == 0 && b[1] == 0
        # No area and no sweep; the normal of its edge, out of the section.
        @test g.face_area[f] === 0.0
        @test iszero(g.face_sweep[1, f]) && iszero(g.face_sweep[2, f])
        @test g.face_normal[f] == SVector(-1.0, 0.0)
        @test g.face_center[f] == (a + b) / 2
        # The area grows at Θ L/2 per unit radius of either node, a finite
        # slope, and does not change as the nodes slide along the axis.
        dA = ForwardDiff.gradient(y -> _geometry(mesh, y).face_area[f], x)
        @test all(isfinite, dA)
        for nd in (n1, n2)
            @test dA[2nd-1] ≈ Θ * abs(b[2] - a[2]) / 2 rtol = 1e-15
            @test dA[2nd] == 0
        end
    end
end

@testset "the faces on the axis of a meridian section" begin
    _axis_faces_of_a_box()
end

# One row of rectangles, 1 m high and revolved over the full turn, has the
# volumes and areas of the cylindrical line of 1 m on the same radii.
function _rectangles_against_the_line(r)
    box = box_mesh(r, [0.0, 1.0]; coordinates = Cylindrical())
    line = line_mesh(r; coordinates = Cylindrical())
    tb, tl = box.topology, line.topology
    gb, gl = _geometry(box), _geometry(line)
    @test n_cells(tb) == n_cells(tl)
    for l = 1:n_cells(tl)
        @test [box.positions[n][1] for n in tb.cells[l].nodes] == r[[l, l + 1, l, l + 1]]
        @test gb.cell_volume[l] ≈ gl.cell_volume[l] rtol = 1e-14
        # Corners 1 and 3 lie on the radial node line l, corners 2 and 4 on l + 1.
        @test gb.cell_node_volume[1, l] + gb.cell_node_volume[3, l] ≈
              gl.cell_node_volume[1, l] rtol = 1e-14
        @test gb.cell_node_volume[2, l] + gb.cell_node_volume[4, l] ≈
              gl.cell_node_volume[2, l] rtol = 1e-14
        # The box's centre is the section's centroid, the line's the midpoint:
        # one radius on a rectangle.
        @test gb.cell_center[l][1] ≈ gl.cell_center[l][1] rtol = 1e-14
    end
    outer = only(boundary_faces(tb, :right))
    @test gb.face_area[outer] ≈ gl.face_area[only(boundary_faces(tl, :top))] rtol = 1e-14
    if r[1] > 0
        inner = only(boundary_faces(tb, :left))
        @test gb.face_area[inner] ≈ gl.face_area[only(boundary_faces(tl, :bottom))] rtol =
            1e-14
    else
        @test gb.face_area[only(axis_faces(tb))] ==
              gl.face_area[only(boundary_faces(tl, :bottom))] ==
              0
    end
end

@testset "a row of rectangles against the cylindrical line: $name" for (name, r) in (
    ("solid", [0.0, 0.002, 0.0045, 0.008, 0.012]),
    ("hollow", [0.003, 0.005, 0.0085, 0.012]),
)
    _rectangles_against_the_line(r)
end

# A meridian section whose radii stretch with height and whose heights rise
# with radius; the axis stays at r = 0.
_rz_wave(x::SVector{2}) =
    SVector(x[1] * (1 + 0.2sin(150x[2])), x[2] + 0.15x[1] + 0.0004sin(400x[1]))

function _wedge_angle_scales_the_measures()
    r, z = collect(range(0, 0.01; length = 5)), collect(range(0, 0.01; length = 5))
    full = box_mesh(r, z; coordinates = Cylindrical(), transform = _rz_wave)
    unit = box_mesh(
        r,
        z;
        coordinates = Cylindrical(),
        transform = _rz_wave,
        cross_section = 1.0,
    )
    @test full.topology.cross_section == 2π
    @test unit.topology.cross_section == 1.0
    @test !isempty(axis_faces(full.topology))
    g, g1 = _geometry(full), _geometry(unit)
    # The extensive measures scale with the wedge angle; the normals and the
    # centres do not depend on it.
    for field in (:face_area, :face_sweep, :cell_volume, :cell_node_volume)
        @test getfield(g1, field) ≈ getfield(g, field) ./ 2π rtol = 1e-15
    end
    for field in (:face_normal, :face_center, :cell_center)
        @test getfield(g1, field) == getfield(g, field)
    end
end

@testset "the wedge angle scales every measure of a meridian section" begin
    _wedge_angle_scales_the_measures()
end

# The hoop stretch of every cell of a distorted section of 4 × 4 cells from the axis,
# its nodes moved from the reference by a scaling of every radius, where it is the
# factor, and by a translation along the axis, where it is one.
function _hoop_stretch()
    r = collect(range(0, 0.01; length = 5))
    mesh = box_mesh(r, r; coordinates = Cylindrical(), transform = _rz_wave)
    n = n_cells(mesh.topology)
    reference = _geometry(mesh)
    stretches(motion) = (
        g = _geometry(mesh, reduce(vcat, map(motion, mesh.positions)));
        [hoop_stretch(g, reference, i) for i = 1:n]
    )
    @test n == 16
    difference = 0.0
    for (factor, motion) in (
        (0.8, x -> SVector(0.8 * x[1], x[2])),
        (1.3, x -> SVector(1.3 * x[1], x[2])),
        (1.0, x -> SVector(x[1], x[2] + 0.004)),
    )
        λ = stretches(motion)
        @test all(i -> isapprox(λ[i], factor; rtol = 1e-14), 1:n)
        difference = max(difference, maximum(abs, λ ./ factor .- 1))
    end
    @info "the hoop stretch under a radial scaling and an axial translation" difference
end

@testset "the hoop stretch of a cell is the radius of its centre over its reference radius" begin
    _hoop_stretch()
end

function _meridian_tags_and_refusals()
    z = [0.0, 0.004, 0.01]
    solid = box_mesh([0.0, 0.003, 0.01], z; coordinates = Cylindrical()).topology
    hollow = box_mesh([0.002, 0.005, 0.01], z; coordinates = Cylindrical()).topology
    # The sides on r = 0 are the axis in place of :left; a hollow box keeps :left.
    @test boundary_tags(solid) == [:axis, :bottom, :right, :top]
    @test boundary_tags(hollow) == [:bottom, :left, :right, :top]
    @test axis_faces(solid) == boundary_faces(solid, :axis)
    @test length(axis_faces(solid)) == length(z) - 1
    @test isempty(axis_faces(hollow))
    # On a planar mesh and on a line, :axis is an ordinary tag.
    square = [SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 1.0), SVector(1.0, 1.0)]
    planar = cell_mesh(
        square,
        [(1, 2, 3, 4)];
        tag = (i, k, s) -> (k, s) == (1, 0) ? :axis : :wall,
    ).topology
    @test boundary_tags(planar) == [:axis, :wall]
    @test isempty(axis_faces(planar))
    line = line_mesh([0.0, 0.002, 0.01]; coordinates = Cylindrical(), bottom = :axis)
    @test boundary_tags(line.topology) == [:axis, :top]
    @test isempty(axis_faces(line.topology))

    # The mesh's dimension plus its revolved directions.
    meshes = (
        line_mesh([0.0, 1.0]),
        line_mesh([0.0, 1.0]; coordinates = Cylindrical()),
        line_mesh([0.0, 1.0]; coordinates = Spherical()),
        box_mesh([0.0, 1.0], [0.0, 1.0]),
        box_mesh([0.0, 1.0], [0.0, 1.0]; coordinates = Cylindrical()),
        box_mesh([0.0, 1.0], [0.0, 1.0], [0.0, 1.0]),
    )
    @test [geometric_dimension(m.topology) for m in meshes] == [1, 2, 3, 2, 3, 3]

    # The refusals, each by name.
    ring = [
        SVector(0.002, 0.0),
        SVector(0.005, 0.0),
        SVector(0.002, 0.004),
        SVector(0.005, 0.004),
    ]
    err = @test_throws ArgumentError cell_mesh(
        ring,
        [(1, 2, 3, 4)];
        tag = (i, k, s) -> (k, s) == (1, 0) ? :axis : :wall,
        coordinates = Cylindrical(),
    )
    @test occursin("the tag :axis is the axis's on a meridian section", err.value.msg)
    @test occursin("off r = 0", err.value.msg)
    err = @test_throws ArgumentError box_mesh(
        [0.0, 1.0],
        [0.0, 1.0];
        coordinates = Spherical(),
    )
    @test occursin("spherical coordinates are a line's", err.value.msg)
    err = @test_throws ArgumentError box_mesh(
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0];
        coordinates = Cylindrical(),
    )
    @test occursin("a mesh of hexahedra is planar", err.value.msg)
    rz(; o...) = box_mesh([0.0, 0.003, 0.01], z; coordinates = Cylindrical(), o...)
    @test rz(cross_section = 2π).topology.cross_section == 2π
    for Θ in (7.0, nextfloat(2π))
        err = @test_throws ArgumentError rz(cross_section = Θ)
        @test occursin("wedge angle, in (0, 2π]", err.value.msg)
    end
    for Θ in (0.0, Inf)
        err = @test_throws ArgumentError rz(cross_section = Θ)
        @test occursin("cross_section must be finite and positive", err.value.msg)
    end
    err = @test_throws ArgumentError box_mesh(
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0];
        cross_section = 0.5,
    )
    @test occursin("a mesh of hexahedra holds its own areas and volumes", err.value.msg)
    # A transform that moves the axis to r = −1 mm: every cell stays valid, and
    # the radius check names the first node beyond the axis.
    err = @test_throws ArgumentError rz(transform = x -> SVector(x[1] - 0.001, x[2]))
    @test occursin("node 1 lies at the negative radius -0.001", err.value.msg)
end

@testset "the tags and the refusals of a meridian section" begin
    _meridian_tags_and_refusals()
end

# The box without keywords: the tensor product of its node coordinates, the
# first axis fastest, its cells in tensor order and its sides tagged by name,
# planar and of measure 1.
function _box_without_keywords(axes...)
    D = length(axes)
    dims = length.(axes)
    ids = LinearIndices(dims)
    positions = [SVector(ntuple(k -> axes[k][I[k]], D)) for I in CartesianIndices(dims)][:]
    # Corner `a` of a cell sits at the offsets of the bits of `a − 1`.
    offset(a) = CartesianIndex(ntuple(k -> ((a - 1) >> (k - 1)) & 1, D))
    cells = [ntuple(a -> ids[I+offset(a)], 1 << D) for I in CartesianIndices(dims .- 1)][:]
    names =
        D == 2 ? ((:left, :right), (:bottom, :top)) :
        ((:left, :right), (:front, :back), (:bottom, :top))
    reference = cell_mesh(positions, cells; tag = (i, k, s) -> names[k][s+1], columns = D)
    mesh = box_mesh(axes...)
    @test mesh.positions == reference.positions
    topo = mesh.topology
    @test topo isa MeshTopology{D,Planar}
    @test topo.cross_section === 1.0
    @test topo.columns === D
    for field in fieldnames(MeshTopology)
        @test getfield(topo, field) == getfield(reference.topology, field)
    end
end

@testset "a box without keywords is planar, of measure 1: $(length(axes))D" for axes in (
    ([0.0, 0.25, 1.0], [0.0, 0.3, 1.0]),
    ([0.0, 0.25, 1.0], [0.0, 0.5, 0.7, 1.0], [0.0, 0.3, 1.0]),
)
    _box_without_keywords(axes...)
end

# The node of an annulus or a sector on radius `i` at angle `j`, and the cell
# from radius `i` to `i + 1` and angle `j` to `j + 1`: the radial index fastest.
_polar_node(i, j, n_r) = i + (j - 1) * n_r
_polar_cell(i, j, n_r) = i + (j - 1) * (n_r - 1)

# The radius index of node `nd` of a polar mesh of `n_r` radii.
_radius_of(nd, n_r) = (nd - 1) % n_r + 1

# An annulus of `n_θ` cells around: a ring that closes on itself, so its
# boundary is its two circles; its nodes at `r_i (cos θ_j, sin θ_j)`, nodes
# and cells numbered with the radial index fastest, each cell's corners in
# tensor order (radial, then counter-clockwise), the last ring of cells
# closing on the first ring's nodes.
function _annulus_topology(r, n_θ)
    mesh = annulus_mesh(r, n_θ)
    topo = mesh.topology
    n_r = length(r)
    @test topo isa MeshTopology{2,Planar}
    @test topo.cross_section === 1.0
    @test n_nodes(topo) == n_r * n_θ
    @test n_cells(topo) == (n_r - 1) * n_θ
    # The rays' edges and the circles' chords.
    @test n_faces(topo) == (n_r - 1) * n_θ + n_r * n_θ
    @test boundary_tags(topo) == [:inner, :outer]
    @test count(f -> f.cells[2] == 0, topo.faces) == 2n_θ
    # No boundary face along θ: each tag's faces are chords of its circle.
    for (tag, i) in ((:inner, 1), (:outer, n_r))
        faces = boundary_faces(topo, tag)
        @test length(faces) == n_θ
        @test all(f -> all(nd -> _radius_of(nd, n_r) == i, topo.faces[f].nodes), faces)
    end
    # Each interior face lies between two cells, the lower-numbered its owner.
    for face in topo.faces
        o, nb = face.cells
        nb == 0 && continue
        @test face.tag === :interior
        @test 1 <= o < nb <= n_cells(topo)
    end
    for j = 1:n_θ, i = 1:n_r
        x = mesh.positions[_polar_node(i, j, n_r)]
        @test norm(x - r[i] * SVector(cospi(2(j - 1) / n_θ), sinpi(2(j - 1) / n_θ))) <=
              1e-15 * r[i]
    end
    @test topo.cells[1].nodes == (1, 2, n_r + 1, n_r + 2)
    for j = 1:n_θ, i = 1:(n_r-1)
        next = j == n_θ ? 1 : j + 1
        @test topo.cells[_polar_cell(i, j, n_r)].nodes == (
            _polar_node(i, j, n_r),
            _polar_node(i + 1, j, n_r),
            _polar_node(i, next, n_r),
            _polar_node(i + 1, next, n_r),
        )
    end
    # The last ring's cells close on nodes 1 … n_r.
    last = [topo.cells[_polar_cell(i, n_θ, n_r)].nodes for i = 1:(n_r-1)]
    @test [c[3] for c in last] == 1:(n_r-1)
    @test [c[4] for c in last] == 2:n_r
end

@testset "an annulus: a ring closed on itself, numbered radially first: $(length(r) - 1) × $n_θ" for (
    r,
    n_θ,
) in (
    ([0.004, 0.01], 3),
    ([0.002, 0.003, 0.0045, 0.006], 3),
    ([0.004, 0.007, 0.01], 8),
    ([0.001, 0.002, 0.004, 0.008, 0.016], 17),
)
    _annulus_topology(r, n_θ)
end

# Every cell of an annulus is valid, its first reference axis outward along
# the radius at its first angle, its second counter-clockwise to the next.
function _annulus_orientation(r, n_θ)
    mesh = annulus_mesh(r, n_θ)
    topo = mesh.topology
    n_r = length(r)
    for j = 1:n_θ, i = 1:(n_r-1)
        p = map(nd -> mesh.positions[nd], topo.cells[_polar_cell(i, j, n_r)].nodes)
        @test all(>(0), corner_jacobians(p))
        θ = 2π * (j - 1) / n_θ
        radial, around = SVector(cos(θ), sin(θ)), SVector(-sin(θ), cos(θ))
        e1, e2 = p[2] - p[1], p[3] - p[1]
        @test norm(e1 / norm(e1) - radial) <= 1e-14
        # The edge to the next angle turns counter-clockwise: r_i sin(2π/n_θ)
        # along the tangent, and to the left of the outward edge.
        @test dot(e2, around) ≈ r[i] * sin(2π / n_θ) rtol = 1e-13
        @test e1[1] * e2[2] - e1[2] * e2[1] > 0
    end
end

@testset "an annulus's cells are valid, outward then counter-clockwise: n_θ = $n_θ" for n_θ in
                                                                                        (
    3,
    4,
    7,
    24,
)
    _annulus_orientation([0.002, 0.003, 0.0045, 0.006], n_θ)
end

# The metric of an annulus at depth Θ: nodes on their circles, the chords'
# area against its closed form, each face's area, the boundary's normals out
# of the ring.
function _annulus_metric(r, n_θ, Θ)
    mesh = annulus_mesh(r, n_θ; cross_section = Θ)
    topo = mesh.topology
    @test topo.cross_section == Θ
    n_r = length(r)
    g = _geometry(mesh)
    for j = 1:n_θ, i = 1:n_r
        @test norm(mesh.positions[_polar_node(i, j, n_r)]) ≈ r[i] rtol = 1e-15
    end
    # n_θ isosceles triangles of apex angle 2π/n_θ per circle.
    chords = (n_θ / 2) * sin(2π / n_θ) * (r[end]^2 - r[1]^2)
    @test sum(g.cell_volume) ≈ Θ * chords rtol = 1e-13
    @test all(>(0), g.cell_volume)
    for f = 1:n_faces(topo)
        a, b = map(nd -> _radius_of(nd, n_r), topo.faces[f].nodes)
        if a == b
            # A chord of circle a.
            @test g.face_area[f] ≈ 2r[a] * sin(π / n_θ) * Θ rtol = 1e-13
        else
            # An edge along a ray, between neighbouring radii.
            @test abs(a - b) == 1
            @test g.face_area[f] ≈ abs(r[b] - r[a]) * Θ rtol = 1e-13
        end
    end
    # A chord's centre is its midpoint, on the bisector of its angle: the
    # outward normal points along it on the outer circle, against it on the
    # inner.
    for (tag, sign) in ((:outer, 1), (:inner, -1)), f in boundary_faces(topo, tag)
        c = g.face_center[f]
        @test norm(g.face_normal[f] - sign * c / norm(c)) <= 1e-13
    end
end

@testset "the metric of an annulus: n_θ = $n_θ, depth $Θ" for n_θ in (3, 12, 50),
    Θ in (1.0, 0.25)

    _annulus_metric([0.003, 0.004, 0.0065, 0.01], n_θ, Θ)
end

# The chords fall short of the annulus by the relative deficit
# d = 1 − sin(2π/n_θ)/(2π/n_θ) = x²/6 − x⁴/120 + …, x = 2π/n_θ: doubling n_θ
# divides it by 4(1 − 3x²/80 + …), which approaches 4 as x² (within 1e-3 of 4
# from n_θ = 96 on; 3.990 at 24, 3.997 at 48).
function _annulus_deficit()
    r = [0.004, 0.006, 0.01]
    disc = π * (r[end]^2 - r[1]^2)
    deficit(n) = 1 - sum(_geometry(annulus_mesh(r, n)).cell_volume) / disc
    closed(n) = 1 - sin(2π / n) / (2π / n)
    departure = Float64[]
    for n in (24, 48, 96, 192)
        ratio = deficit(n) / deficit(2n)
        # The areas hold to 1e-13 of their closed form, so the ratio to 1e-8
        # of the closed form's, the deficit at n_θ = 384 being 4.5e-5.
        @test ratio ≈ closed(n) / closed(2n) rtol = 1e-8
        n >= 96 && @test abs(ratio - 4) <= 1e-3
        push!(departure, 4 - ratio)
    end
    @test all(>(0), departure)
    @test issorted(departure; rev = true)
end

@testset "the area deficit of an annulus's chords falls as n_θ⁻²" begin
    _annulus_deficit()
end

# A sector on non-uniform angles: its tags and their faces, the rays'
# outward normals, its area against the chords' closed form.
function _sector_metric()
    r = [0.005, 0.01, 0.02]
    θ = [0.1, 0.35, 0.5, 0.95, 1.6]
    n_r, n_a = length(r), length(θ)
    mesh = sector_mesh(r, θ)
    topo = mesh.topology
    @test topo isa MeshTopology{2,Planar}
    @test topo.cross_section === 1.0
    @test n_nodes(topo) == n_r * n_a
    @test n_cells(topo) == (n_r - 1) * (n_a - 1)
    @test n_faces(topo) == (n_r - 1) * n_a + n_r * (n_a - 1)
    @test boundary_tags(topo) == [:inner, :outer, :start, :stop]
    @test length.(boundary_faces.(Ref(topo), [:inner, :outer, :start, :stop])) ==
          [n_a - 1, n_a - 1, n_r - 1, n_r - 1]
    for j = 1:n_a, i = 1:n_r
        x = mesh.positions[_polar_node(i, j, n_r)]
        @test norm(x - r[i] * SVector(cos(θ[j]), sin(θ[j]))) <= 1e-15 * r[i]
    end
    for j = 1:(n_a-1), i = 1:(n_r-1)
        nodes = topo.cells[_polar_cell(i, j, n_r)].nodes
        @test nodes == (
            _polar_node(i, j, n_r),
            _polar_node(i + 1, j, n_r),
            _polar_node(i, j + 1, n_r),
            _polar_node(i + 1, j + 1, n_r),
        )
        @test all(>(0), corner_jacobians(map(nd -> mesh.positions[nd], nodes)))
    end
    g = _geometry(mesh)
    # :start lies on the ray at θ[1], :stop on the ray at θ[end]; each is
    # outward, the ray's direction turned clockwise at the start and
    # counter-clockwise at the stop.
    for (tag, j, n) in (
        (:start, 1, SVector(sin(θ[1]), -cos(θ[1]))),
        (:stop, n_a, SVector(-sin(θ[end]), cos(θ[end]))),
    )
        for f in boundary_faces(topo, tag)
            @test all(nd -> (nd - 1) ÷ n_r + 1 == j, topo.faces[f].nodes)
            @test norm(g.face_normal[f] - n) <= 1e-15
            a, b = map(nd -> _radius_of(nd, n_r), topo.faces[f].nodes)
            @test g.face_area[f] ≈ abs(r[b] - r[a]) rtol = 1e-13
        end
    end
    for (tag, i) in ((:inner, 1), (:outer, n_r)), f in boundary_faces(topo, tag)
        @test all(nd -> _radius_of(nd, n_r) == i, topo.faces[f].nodes)
    end
    chords = sum(sin(θ[j+1] - θ[j]) / 2 for j = 1:(n_a-1)) * (r[end]^2 - r[1]^2)
    @test sum(g.cell_volume) ≈ chords rtol = 1e-13
end

@testset "a sector: its tags, its rays' normals and its area" begin
    _sector_metric()
end

# A sector nearly a full turn is accepted while each of its cells spans less
# than π, and refused as not valid where one cell spans more; a cell spanning
# Float64(π), just below π, is accepted, its area small and positive.
function _sector_spans()
    r = [0.01, 0.015, 0.02]
    for θ in (collect(range(0.0, 2π - 0.05; length = 9)), [0.0, π - 0.025, 2π - 0.05])
        mesh = sector_mesh(r, θ)
        topo = mesh.topology
        @test n_cells(topo) == (length(r) - 1) * (length(θ) - 1)
        @test mesh.topology.columns !== nothing
        for c in topo.cells
            @test all(>(0), corner_jacobians(map(nd -> mesh.positions[nd], c.nodes)))
        end
        g = _geometry(mesh)
        chords = sum(sin(θ[j+1] - θ[j]) / 2 for j = 1:(length(θ)-1)) * (r[end]^2 - r[1]^2)
        @test sum(g.cell_volume) ≈ chords rtol = 1e-13
    end
    err = @test_throws ArgumentError sector_mesh(r, [0.0, 2π - 0.05])
    @test occursin("cell 1 is not valid", err.value.msg)
    @test occursin("corner node 1", err.value.msg)
    half = sector_mesh(r[1:2], [0.0, π])
    @test half.topology.columns === nothing
    p = map(nd -> half.positions[nd], half.topology.cells[1].nodes)
    J = corner_jacobians(p)
    @test sin(Float64(π)) > 0
    @test all(>(0), J)
    @test all(<(1e-15 * (r[2] - r[1]) * r[2]), J)
end

@testset "a sector of nearly a full turn, and of a cell spanning Float64(π)" begin
    _sector_spans()
end

# The refusals of the polar generators, each by its message's key words.
function _polar_refusals()
    for (build, words) in (
        (() -> annulus_mesh([0.01], 6), ("at least two radii",)),
        (() -> annulus_mesh([0.0, 0.01], 6), ("positive inner radius", "solid disc")),
        (() -> annulus_mesh([-0.01, 0.01], 6), ("positive inner radius", "solid disc")),
        (() -> annulus_mesh([0.01, 0.01, 0.02], 6), ("radii", "increase strictly")),
        (() -> annulus_mesh([0.02, 0.01], 6), ("radii", "increase strictly")),
        (() -> annulus_mesh([0.01, 0.02], 2), ("at least three cells around",)),
        (() -> annulus_mesh([0.01, 0.02], 0), ("at least three cells around",)),
        (() -> sector_mesh([0.01], [0.0, 1.0]), ("at least two radii",)),
        (
            () -> sector_mesh([0.0, 0.01], [0.0, 1.0]),
            ("positive inner radius", "solid disc"),
        ),
        (() -> sector_mesh([0.02, 0.01], [0.0, 1.0]), ("radii", "increase strictly")),
        (() -> sector_mesh([0.01, 0.02], [0.5]), ("at least two node angles",)),
        (
            () -> sector_mesh([0.01, 0.02], [0.0, 1.0, 1.0]),
            ("node angles", "increase strictly"),
        ),
        (
            () -> sector_mesh([0.01, 0.02], [0.0, 2.0, 1.5]),
            ("node angles", "increase strictly"),
        ),
        (
            () -> sector_mesh([0.01, 0.02], [0.0, 2π]),
            ("less than a full turn", "annulus_mesh"),
        ),
        (
            () -> sector_mesh([0.01, 0.02], [-1.0, 2.0, 5.5]),
            ("less than a full turn", "annulus_mesh"),
        ),
        (
            () -> sector_mesh([0.01, 0.02], [0.0, 3.5]),
            ("cell 1 is not valid", "corner node 1"),
        ),
        # The cell from angle 1 to 4.5 rad, cell 3, spans more than π: its
        # Jacobian is negative at its first corner, node 4.
        (
            () -> sector_mesh([0.01, 0.02, 0.03], [0.0, 1.0, 4.5]),
            ("cell 3 is not valid", "corner node 4"),
        ),
    )
        err = @test_throws ArgumentError build()
        for w in words
            @test occursin(w, err.value.msg)
        end
    end
end

@testset "the refusals of the polar generators" begin
    _polar_refusals()
end

# Neither polar generator pins a node unless `pinned` names a tag; `fixed`
# pins every node; `lagrangian` passes through.
function _polar_pinning()
    r = [0.01, 0.015, 0.02]
    n_r, n_θ = length(r), 5
    ring(; o...) = annulus_mesh(r, n_θ; o...).topology
    @test ring().pinned == Int[]
    @test !is_fixed(ring())
    @test ring(pinned = (:inner,)).pinned == [_polar_node(1, j, n_r) for j = 1:n_θ]
    @test ring(pinned = (:outer,)).pinned == [_polar_node(n_r, j, n_r) for j = 1:n_θ]
    @test ring(fixed = true).pinned == collect(1:(n_r*n_θ))
    @test is_fixed(ring(fixed = true))
    @test ring(lagrangian = [5, 2, 5]).lagrangian == [2, 5]
    @test_throws "cannot pin :bottom" annulus_mesh(r, n_θ; pinned = (:bottom,))
    @test_throws "cannot pin :start" annulus_mesh(r, n_θ; pinned = (:start,))
    θ = [0.0, 0.4, 1.0]
    wedge(; o...) = sector_mesh(r, θ; o...).topology
    @test wedge().pinned == Int[]
    @test wedge(pinned = (:inner,)).pinned == [_polar_node(1, j, n_r) for j = 1:3]
    @test wedge(pinned = (:start,)).pinned == collect(1:n_r)
    @test wedge(pinned = (:stop, :start)).pinned == [1:n_r; (2n_r+1):(3n_r)]
    @test is_fixed(wedge(fixed = true))
    @test wedge(fixed = true).pinned == collect(1:(3n_r))
end

@testset "the polar generators pin no node unless asked" begin
    _polar_pinning()
end
