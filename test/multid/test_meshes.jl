using Test
using ForwardDiff
using LinearAlgebra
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

@testset "above its floors the metric is the unguarded formulas' in every bit: $(D)D $name" for (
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
    for y in (x, duals...)
        g = _geometry(mesh, y)
        h = _unguarded!(MeshGeometry{eltype(y)}(topo), y, topo)
        for field in fieldnames(MeshGeometry)
            @test _bits_equal(getfield(g, field), getfield(h, field))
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
