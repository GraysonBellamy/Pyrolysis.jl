# ============================================================================
# Potential closure
# ============================================================================

"""
	PotentialClosure <: Closure

The node velocities of a moving mesh of any dimension from one multiplier `φᵢ`
per cell: the velocity of minimum discrete `L²` norm, `Σ_n W_n |w_n|²`, that
satisfies the volume balance of every live cell,

	0 = Σ_f σ_f Σ_q s_{q,f} · w_q − (θᵢ − θ_A) Vᵢ,

with `s_{q,f}` the sweep vectors of the faces (`MeshGeometry.face_sweep`) and
`θᵢ` the cell's reaction strain rate. Its stationarity condition is
`w = W⁻¹ Dᵀ φ` with `D` the sweep operator over the free velocity
components and `W` the lumped node volumes of the live cells: each node's
velocity is a local function of the multipliers of the live cells around
it, written before the kernels run, and each cell's balance is the
algebraic row of its multiplier. Both rows are local; the global system
`D W⁻¹ Dᵀ φ = (θ − θ_A) V` that the rows imply is solved only for the
consistent initial state ([`consistent_multipliers`](@ref)), never inside
the residual. The weight is the lumped volume: two unit squares side by side
under a uniform expansion with their lateral motion suppressed move
uniformly.

`cell_weight` holds a positive weight `ψᵢ` per cell, or `nothing` for one alike. A
cell enters both the gradient and the lumped volumes of its nodes with it,
`w_n = Σ_i ψᵢ φᵢ s_{i,n} / Σ_i ψᵢ W_{i,n}` with `s_{i,n}` cell `i`'s part of the
node's sweep vectors and `W_{i,n}` its part of the node's volume, so a motion that is
uniform under equal weights is uniform under any, and only the ratio of neighbouring
weights tells: it is the balance of the freedom the cells' balances leave.

`free` holds the subspace each node's velocity may move in, the velocity's
stationarity condition being taken on it alone: `D` flags per node where every
held direction is a coordinate axis, else the orthogonal projectors of
[`NodeDirections`](@ref). A node held in every direction is at rest. `corners[n]`
lists the `(cell, corner)` pairs of node `n` and `sweeps[n]` the `(cell, face, q,
σ)` terms of its sweep vectors; a dead cell contributes to neither.

`lateral` is `nothing`, or the [`LateralStretch`](@ref) of a material whose cross
section follows a lateral shrinkage law: every node's velocity along the lateral
axis is then the law's, `w = W⁻¹ Dᵀ φ + u` with `u` the prescribed part, and each
balance takes the share of `θ_A` the section does not resolve.
"""
struct PotentialClosure{F,X,L} <: Closure
    free::F
    corners::Vector{Vector{Tuple{Int,Int}}}
    sweeps::Vector{Vector{NTuple{4,Int}}}
    cell_weight::X
    lateral::L
end

const WeightedPotentialClosure{F} = PotentialClosure{F,Vector{Float64}}

"""
	NodeDirections{D}

The subspace each node's velocity may move in, as its orthogonal projector: the
unit matrix at a free node, `d dᵀ` at a node of a column of direction `d`,
`I − n nᵀ` at a node held along the unit vector `n` alone, zero at a node at
rest.
"""
struct NodeDirections{D,L}
    projector::Vector{SMatrix{D,D,Float64,L}}
end

"""
	PotentialClosure(topology; slip = (), columns = false, cell_weight = nothing,
	                 lateral = nothing)

The potential closure of a mesh: the pinned nodes at rest, and on the faces of
each pair of `slip` the velocity component `k` zero (`tag => k`) or its component
along the unit vector `n` (`tag => n`: the normal the tag's faces share, which `setup`
passes for a symmetry plane and for a wall written `tag => :normal` where that normal
is no coordinate axis), a wall or a plane the mesh slides along.
With `columns` every node keeps to the direction of its column, which the mesh
declares ([`MeshTopology`](@ref)): the column closure, whose cells' balances fix
the motion along the columns up to one freedom per level of cells, the least
lumped-volume norm's to choose. `cell_weight` is the cells' weights in that norm, one
positive number per cell. `lateral` is a [`LateralStretch`](@ref), which needs
every held direction to be a coordinate axis: along its axis every node, a pinned
one too, moves by the law.
"""
function PotentialClosure(
    topo::MeshTopology{D};
    slip = (),
    columns::Bool = false,
    cell_weight::Union{Nothing,Vector{Float64}} = nothing,
    lateral = nothing,
) where {D}
    is_fixed(topo) && throw(ArgumentError("a fixed mesh has no node velocities to close"))
    columns &&
        topo.columns === nothing &&
        throw(
            ArgumentError(
                "the column closure needs a mesh that declares its columns (`columns` of " *
                "its generator)",
            ),
        )
    declared = columns ? topo.columns : nothing
    nn = n_nodes(topo)
    free =
        declared isa Union{Nothing,Int} && all(((tag, k),) -> k isa Integer, slip) ?
        _free_components(topo, slip, declared) : _free_directions(topo, slip, declared)
    corners = [Tuple{Int,Int}[] for _ = 1:nn]
    sweeps = [NTuple{4,Int}[] for _ = 1:nn]
    for i = 1:n_cells(topo)
        for (a, nd) in enumerate(topo.cells[i].nodes)
            push!(corners[nd], (i, a))
        end
        for f in topo.cells[i].faces
            σ = topo.faces[f].cells[1] == i ? 1 : -1
            for (q, nd) in enumerate(topo.faces[f].nodes)
                push!(sweeps[nd], (i, f, q, σ))
            end
        end
    end
    lateral === nothing ||
        free isa BitVector ||
        throw(
            ArgumentError(
                "a lateral shrinkage law needs every held direction to be a coordinate axis",
            ),
        )
    return PotentialClosure(free, corners, sweeps, cell_weight, lateral)
end

"""
	nodes_at_rest(closure, topology) -> BitVector

The nodes a [`PotentialClosure`](@ref) holds in every direction, whatever holds
them: the pinned nodes, and those whose column a wall, a symmetry plane or an
axis stops. Under a lateral shrinkage law such a node is held along its column,
the law still moving it across. None under any other closure, whose rows are not
read here.
"""
nodes_at_rest(cl::PotentialClosure{BitVector}, topo::MeshTopology{D}) where {D} =
    BitVector(!any(k -> cl.free[D*(nd-1)+k], 1:D) for nd = 1:n_nodes(topo))
nodes_at_rest(cl::PotentialClosure{<:NodeDirections}, ::MeshTopology) =
    BitVector(iszero(P) for P in cl.free.projector)
nodes_at_rest(::Closure, topo::MeshTopology) = falses(n_nodes(topo))

"""
	held_positions(closure) -> BitVector or nothing

The coordinates of the nodes the closure never moves, `D` flags per node, whatever
the state: those of the velocity components it holds at zero. `nothing` on a
fixed mesh, under the balance rows, and where the closure holds a direction that
is no coordinate axis ([`NodeDirections`](@ref)).
"""
held_positions(cl::PotentialClosure{BitVector}) = .!cl.free
held_positions(::Union{Nothing,Closure}) = nothing

# The free components of every node: those of no pinned node, the axis's alone
# where the columns run along one, and none a slip wall holds.
function _free_components(topo::MeshTopology{D}, slip, axis) where {D}
    nn = n_nodes(topo)
    free = trues(D * nn)
    for p in topo.pinned, k = 1:D
        free[D*(p-1)+k] = false
    end
    if axis !== nothing
        for nd = 1:nn, k = 1:D
            k == axis || (free[D*(nd-1)+k] = false)
        end
    end
    for (tag, k) in slip
        1 <= k <= D || throw(ArgumentError("a slip wall fixes a component in 1:$D"))
        for f in boundary_faces(topo, tag), nd in topo.faces[f].nodes
            free[D*(nd-1)+k] = false
        end
    end
    return free
end

# The free subspace of every node: the direction of its column, or the whole
# space, less the directions held there; nothing at a pinned node.
function _free_directions(topo::MeshTopology{D}, slip, columns) where {D}
    unit(k::Integer) = SVector{D,Float64}(ntuple(i -> i == k, Val(D)))
    projector = map(1:n_nodes(topo)) do nd
        columns === nothing && return SMatrix{D,D,Float64}(I)
        d = columns isa Integer ? unit(columns) : columns[nd]
        d * d'
    end
    for p in topo.pinned
        projector[p] = zero(projector[p])
    end
    for (tag, held) in slip
        held isa Integer &&
            !(1 <= held <= D) &&
            throw(ArgumentError("a slip wall fixes a component in 1:$D"))
        n = held isa Integer ? unit(held) : SVector{D,Float64}(held)
        for nd in
            unique(nd for f in boundary_faces(topo, tag) for nd in topo.faces[f].nodes)
            s = dot(n, projector[nd] * n)
            columns === nothing ||
                s <= 1e-12 ||
                s >= 1 - 1e-12 ||
                throw(
                    ArgumentError(
                        "the column at node $nd crosses the wall :$tag obliquely: under " *
                        "the column closure a wall holds the columns it contains in its " *
                        "plane, or the end of the columns normal to it at rest",
                    ),
                )
            projector[nd] = _without(projector[nd], n)
        end
    end
    return NodeDirections(projector)
end

# The projector on the part of `P`'s subspace normal to the unit vector `n`; `P`
# itself where `n` is normal to the subspace. A projector's trace is its
# subspace's dimension, so one left at round-off is the zero of a node at rest.
function _without(P::SMatrix, n::SVector)
    v = P * n
    s = dot(n, v)
    s > 1e-12 || return P
    Q = P - (v * v') / s
    return tr(Q) > 0.5 ? Q : zero(Q)
end

# The part of the vector `G` in the free subspace of node `nd`, over the weight
# `W`: the node's velocity.
@inline _node_velocity(free::NodeDirections, G, W, nd::Int) =
    W > 0 ? free.projector[nd] * G / W : zero(G)

# `slope` plus the squared length of the free part of `G` at node `nd` over the
# weight `W`: the node's share of a balance row's derivative in its own
# multiplier.
@inline function _add_slope(slope, free::BitVector, G::SVector{D}, W, nd::Int) where {D}
    for k = 1:D
        free[D*(nd-1)+k] && (slope += G[k]^2 / W)
    end
    return slope
end
@inline _add_slope(slope, free::NodeDirections, G::SVector, W, nd::Int) =
    slope + dot(G, free.projector[nd] * G) / W

# The lumped volume of node `nd` over the live cells.
@inline function _node_weight(cl::PotentialClosure, g::MeshGeometry, active, nd::Int)
    W = zero(eltype(g.cell_volume))
    @inbounds for (i, a) in cl.corners[nd]
        active[i] && (W += g.cell_node_volume[a, i])
    end
    return W
end

function _node_weight(cl::WeightedPotentialClosure, g::MeshGeometry, active, nd::Int)
    W = zero(eltype(g.cell_volume))
    @inbounds for (i, a) in cl.corners[nd]
        active[i] && (W += cl.cell_weight[i] * g.cell_node_volume[a, i])
    end
    return W
end

# (Dᵀ φ) at node `nd`: Σ over the live cells around it of φᵢ Σ_f σ s_{q,f}.
@inline function _node_gradient(
    cl::PotentialClosure,
    g::MeshGeometry{D},
    active,
    φ,
    nd::Int,
) where {D}
    G = zero(SVector{D,promote_type(eltype(eltype(g.face_sweep)), eltype(φ))})
    @inbounds for (i, f, q, σ) in cl.sweeps[nd]
        active[i] && (G += (σ * φ[i]) * g.face_sweep[q, f])
    end
    return G
end

function _node_gradient(
    cl::WeightedPotentialClosure,
    g::MeshGeometry{D},
    active,
    φ,
    nd::Int,
) where {D}
    G = zero(SVector{D,promote_type(eltype(eltype(g.face_sweep)), eltype(φ))})
    @inbounds for (i, f, q, σ) in cl.sweeps[nd]
        active[i] && (G += (σ * cl.cell_weight[i] * φ[i]) * g.face_sweep[q, f])
    end
    return G
end

# The slope of cell `i`'s balance in its own multiplier from that of its squared
# sweeps over the node weights: its multiplier enters the velocities by its weight.
@inline _own_slope(::PotentialClosure, i::Int, slope) = slope
@inline _own_slope(cl::WeightedPotentialClosure, i::Int, slope) = cl.cell_weight[i] * slope

# The derivative of cell `i`'s balance row in its own multiplier, from the free
# subspaces and the node weights the closure's velocities read:
# `Σ_n |P_n Σ_f σ s_{q(n),f}|² / W_n` over the cell's nodes `n` of positive weight
# `W_n` over the live cells `active`, `P_n` the projection on the node's free subspace,
# times the cell's weight where the cells are weighted.
@inline function _multiplier_slope(
    cl::PotentialClosure,
    topo::MeshTopology,
    g::MeshGeometry,
    active,
    i::Int,
)
    slope = zero(eltype(g.face_area))
    @inbounds for nd in topo.cells[i].nodes
        W = _node_weight(cl, g, active, nd)
        W > 0 || continue
        G = zero(eltype(g.face_sweep))
        for (j, f, q, σ) in cl.sweeps[nd]
            j == i && (G += σ * g.face_sweep[q, f])
        end
        slope = _add_slope(slope, cl.free, G, W, nd)
    end
    return _own_slope(cl, i, slope)
end

@inline correction!(ds, cl::PotentialClosure, setup) = _potential_velocities!(ds.w, cl, ds)

# The node velocities w = W⁻¹ Dᵀ φ over the free components, zero elsewhere.
function _potential_velocities!(
    w,
    cl::PotentialClosure,
    ds::DerivedState{NC,T,<:MeshGeometry{D}},
) where {NC,T,D}
    g = ds.geometry
    @inbounds for nd in eachindex(cl.corners)
        W = _node_weight(cl, g, ds.active, nd)
        G = _node_gradient(cl, g, ds.active, ds.multiplier, nd)
        for k = 1:D
            j = D * (nd - 1) + k
            w[j] = cl.free[j] && W > 0 ? G[k] / W : zero(eltype(w))
        end
    end
    return w
end

# The same in a subspace per node: w = W⁻¹ P Dᵀ φ.
function _potential_velocities!(
    w,
    cl::PotentialClosure{<:NodeDirections},
    ds::DerivedState{NC,T,<:MeshGeometry{D}},
) where {NC,T,D}
    g = ds.geometry
    @inbounds for nd in eachindex(cl.corners)
        W = _node_weight(cl, g, ds.active, nd)
        G = _node_gradient(cl, g, ds.active, ds.multiplier, nd)
        v = _node_velocity(cl.free, G, W, nd)
        for k = 1:D
            w[D*(nd-1)+k] = v[k]
        end
    end
    return w
end

function closure_rows!(
    c::Contributions{NC},
    cl::PotentialClosure,
    ds::DerivedState{NC},
    topo::MeshTopology,
    material::Material{NC},
    t,
) where {NC}
    @inbounds for i = 1:n_cells(topo)
        V = ds.V_eval[i]
        dξ = ntuple(j -> c.S_mass[j, i] / V, Val(NC))
        c.θ[i] = volume_change_rate(dξ, material)
    end
    multiplier_rows!(c, cl, ds, topo)
    return nothing
end

"""
	multiplier_rows!(c, closure::PotentialClosure, ds, topology)

The residuals `c.r_multiplier` of the cells' balances at the node velocities
`ds.w` and the strain rates `c.θ`.
"""
function multiplier_rows!(
    c::Contributions,
    cl::PotentialClosure,
    ds::DerivedState,
    topo::MeshTopology,
)
    g = ds.geometry
    θ_A = ds.θ_A[]
    @inbounds for i = 1:n_cells(topo)
        c.r_multiplier[i] = _sweep_rate(g, topo, i, ds.w) - (c.θ[i] - θ_A) * ds.V_eval[i]
    end
    return nothing
end

# The sweep operator over the live cells and the free components of the nodes
# they hold, with those components' weights: D (live cells × components) and W.
function _operator(
    cl::PotentialClosure,
    topo::MeshTopology{D},
    g::MeshGeometry,
    active,
) where {D}
    live = findall(active)
    row = zeros(Int, n_cells(topo))
    row[live] .= 1:length(live)
    # The free components of the nodes some live cell holds: a node only dead
    # cells hold has no balance to enter and no weight.
    held = [any(((i, a),) -> active[i], cl.corners[nd]) for nd in eachindex(cl.corners)]
    cols = [j for j in findall(cl.free) if held[(j-1)÷D+1]]
    col = zeros(Int, length(cl.free))
    col[cols] .= 1:length(cols)
    I_, J_, V_ = Int[], Int[], Float64[]
    for nd in eachindex(cl.sweeps), (i, f, q, σ) in cl.sweeps[nd], k = 1:D
        j = D * (nd - 1) + k
        (active[i] && col[j] != 0) || continue
        push!(I_, row[i])
        push!(J_, col[j])
        push!(V_, σ * g.face_sweep[q, f][k])
    end
    Dop = sparse(I_, J_, V_, length(live), length(cols))
    W = [_node_weight(cl, g, active, (j - 1) ÷ D + 1) for j in cols]
    return Dop, W, live
end

# The same in a subspace per node: D P over the components of the nodes that may
# move, so that `D P W⁻¹ (D P)ᵀ` is the operator of the constrained velocities (a
# projector is its own square).
function _operator(
    cl::PotentialClosure{<:NodeDirections},
    topo::MeshTopology{D},
    g::MeshGeometry,
    active,
) where {D}
    live = findall(active)
    row = zeros(Int, n_cells(topo))
    row[live] .= 1:length(live)
    P = cl.free.projector
    moves = [
        !iszero(P[nd]) && any(((i, a),) -> active[i], cl.corners[nd]) for
        nd in eachindex(cl.corners)
    ]
    nodes = findall(moves)
    place = zeros(Int, length(moves))
    place[nodes] .= 1:length(nodes)
    I_, J_, V_ = Int[], Int[], Float64[]
    for nd in nodes, (i, f, q, σ) in cl.sweeps[nd]
        active[i] || continue
        v = P[nd] * (σ * g.face_sweep[q, f])
        for k = 1:D
            push!(I_, row[i])
            push!(J_, D * (place[nd] - 1) + k)
            push!(V_, v[k])
        end
    end
    Dop = sparse(I_, J_, V_, length(live), D * length(nodes))
    W = [_node_weight(cl, g, active, nd) for nd in nodes for _ = 1:D]
    return Dop, W, live
end

# The dense kernels of a sparse factorization (CHOLMOD's supernodal, SPQR's,
# UMFPACK's), and of CHOLMOD's supernodal solve, are the process's BLAS, and the
# last bits of their results follow BLAS's thread count. `f` runs with that count
# at one. The count is the process's, so concurrent factorizations share one
# guard: the first to enter saves the count it finds and sets one thread unless
# the count is one already, and the last to leave restores the count saved.
const _BLAS_GUARD = ReentrantLock()
const _BLAS_HOLDERS = Ref(0)
const _BLAS_FOUND = Ref(1)

function _on_one_blas_thread(f::F) where {F}
    @lock _BLAS_GUARD begin
        if _BLAS_HOLDERS[] == 0
            _BLAS_FOUND[] = BLAS.get_num_threads()
            _BLAS_FOUND[] == 1 || BLAS.set_num_threads(1)
        end
        _BLAS_HOLDERS[] += 1
    end
    try
        return f()
    finally
        @lock _BLAS_GUARD begin
            _BLAS_HOLDERS[] -= 1
            if _BLAS_HOLDERS[] == 0 && _BLAS_FOUND[] != 1
                BLAS.set_num_threads(_BLAS_FOUND[])
            end
        end
    end
end

"""
	rank_check(closure::PotentialClosure, topology, geometry; active = all) -> Bool

Whether the balances of the live cells determine the multipliers at the
metrics `geometry`: the sweep operator over the free components has full row
rank, so `D W⁻¹ Dᵀ` is symmetric positive definite. A body with no free
component on some live cell's faces, or fully pinned, fails. The rank is that of
a sparse rank-revealing QR of `Dᵀ` (SuiteSparse's SPQR), which takes a column whose
remaining norm is at most `20 (m + n) ε` times the largest column norm of the
`m × n` matrix `Dᵀ` as dependent. The factorization runs the process's BLAS on
one thread.
"""
function rank_check(
    cl::PotentialClosure,
    topo::MeshTopology,
    g::MeshGeometry;
    active::AbstractVector{Bool} = trues(n_cells(topo)),
)
    Dop, W, live = _operator(cl, topo, g, active)
    isempty(live) && return true
    all(>(0), W) || return false
    transposed = sparse(Dop')
    largest = maximum(j -> norm(view(transposed, :, j)), axes(transposed, 2))
    tolerance = 20 * sum(size(transposed)) * eps() * largest
    return _on_one_blas_thread(() -> rank(qr(transposed; tol = tolerance))) == length(live)
end

"""
	consistent_multipliers(closure::PotentialClosure, c, ds, topology) -> φ

The multipliers whose velocities satisfy every live cell's balance at the
derived state `ds`, given the strain rates in `c.θ` and the lateral rate in
`ds.θ_A`: one sparse symmetric positive-definite solve of
`D W⁻¹ Dᵀ φ = (θ − θ_A) V`, outside the residual, refused where the system
is singular (see [`rank_check`](@ref)); under a lateral law the right-hand side
is `(θ − θ_⊥) V` less the sweep of the law's velocities. Under cell weights `ψ` the
operator is `D W⁻¹ Dᵀ Ψ`, and the system solved is that of `√ψ φ` with each balance
times `√ψ`, which is symmetric. Dead cells get zero. The factorization and the solve
run the process's BLAS on one thread, so that the multipliers' last bits do not
depend on its thread count.
"""
function consistent_multipliers(
    cl::PotentialClosure,
    c::Contributions,
    ds::DerivedState,
    topo::MeshTopology,
)
    g = ds.geometry
    Dop, W, live = _operator(cl, topo, g, ds.active)
    b = _balance_rates(cl, c, ds, topo, live)
    S, s = _symmetrized(cl, Dop, b, live)
    A = Symmetric(S * Diagonal(1 ./ W) * S')
    refused =
        ArgumentError("the potential closure's balances do not determine the multipliers")
    y = _on_one_blas_thread() do
        F = cholesky(A; check = false)
        issuccess(F) || throw(refused)
        return F \ s
    end
    # A singular system can factor through round-off pivots: the velocities must
    # also satisfy the balances, to round-off of the balances' own terms, which on a
    # mesh of many columns are far larger than `b` where one column alone shrinks.
    # Multipliers in the system's null space move no node, however large they are, so
    # they leave the balances unmet.
    w = (S' * y) ./ W
    terms = norm(b) + norm(abs.(Dop) * abs.(w))
    norm(Dop * w - b) <= 1e-10 * terms || throw(refused)
    φ = zeros(n_cells(topo))
    φ[live] = _unsymmetrized(cl, y, live)
    return φ
end

# The right-hand side of the live cells' balances: the volume rates the node velocities
# the multipliers give must sweep.
_balance_rates(::PotentialClosure, c, ds, topo, live) =
    [(c.θ[i] - ds.θ_A[]) * ds.V_eval[i] for i in live]

# The balances and the right-hand side of the live cells `live` times the square roots
# of the cells' weights, and the multipliers from the solution of that system.
_symmetrized(::PotentialClosure, Dop, b, live) = (Dop, b)
function _symmetrized(cl::WeightedPotentialClosure, Dop, b, live)
    s = sqrt.(cl.cell_weight[live])
    return Diagonal(s) * Dop, s .* b
end
_unsymmetrized(::PotentialClosure, y, live) = y
_unsymmetrized(cl::WeightedPotentialClosure, y, live) = y ./ sqrt.(cl.cell_weight[live])
