# ============================================================================
# Sparsity pattern from connectivity
# ============================================================================

"""
	jacobian_pattern(def::ResidualDefinition) -> SparseMatrixCSC{Bool,Int}
	jacobian_pattern(layout, topology; closure = nothing, reach = 1,
	                 reconstruction = false, radiation_reach = nothing)

The structural pattern of the residual's Jacobian, from the connectivity
alone: the cells within `reach` faces of a cell, their nodes, the nodes'
cells. The definition supplies the closure, with its correction, and the
reach of the cell rows: two faces where a kernel reads a neighbour's
neighbour (inventory fluxes relative to the mesh, whose face states are
reconstructed from two cells upwind, `RelativeFluxKernel`; conduction with
its cross-diffusion part, which reads the neighbours' least-squares
gradients; the two-point form, [`TwoPoint`](@ref), has none), one otherwise.

- A cell row (a mass, the energy, the history pair, the deformation gradient)
  reaches those rows' unknowns in the cells within the reach and, on a moving
  mesh, the positions of their nodes: conduction reads the neighbouring cell
  centers, the concentrations the neighbours' volumes, the relative fluxes
  everything the corrections of the cell's nodes read; under a prescribed
  mesh velocity with relative fluxes, the velocities of its nodes. On a line
  it reads every radiation row of its two faces; under a variable cross
  section, the area.
- A radiation row of face `f` (a line) reaches, by the kernel's
  `radiation_reach`, its own family at `f` and at the face upstream of it in
  its direction of travel, the rows its reach names at `f` and, at the back
  face, the beams it reflects; and
  the unknowns of the cells on either side of its
  face (the attenuation and emission of the cell it leaves, the emissivity
  or absorptivity of the exposed cell), on a moving mesh the positions of
  nodes `f − 1 … f + 1`, and the area.
- A node-position row reaches its node's velocity, or, when the closure's
  unknowns are the cells' multipliers, the multipliers of the cells around
  the node and the positions of their nodes (`w = W⁻¹ Dᵀ φ`).
- A velocity row reaches its node's velocity and position. On a line a
  balance row also reaches the velocities and positions of its cell's other
  node, the masses and energy of its cell (through the strain rate), the
  area and the lateral rate, and under a [`LayerCorrection`](@ref) what the
  corrections of its cell's two nodes read: the positions of the nodes of
  the cells beside it. A prescribed velocity reaches its node's position.
- A multiplier row reaches the multipliers of the cells that share a node
  with its cell, the positions of their nodes (through the velocities of its
  cell's nodes), and its cell's masses and energy.
- A deformation-gradient row also reaches the velocities of its cell's
  nodes, or the multipliers and node positions those velocities read.
- Under a variable cross section on a mesh of more dimensions a node-position,
  multiplier or deformation-gradient row also reaches the area, which every
  metric reads, and the lateral rate, which every node velocity reads.
- Under a variable cross section the area row reaches every cell's history
  pair and the area, and the lateral-rate row everything the history rows
  reach, the history pair, the area and the lateral rate: the two dense rows
  of [`dense_rows`](@ref).

Every row holds its diagonal. The pattern is fixed for a solve: dead rows
keep their entries and take zero values. The mass row and column of a
component a cell does not hold ([`ComponentMask`](@ref)) keep their diagonal
only: the state mapping reads that mass as zero and its row is an identity
row. So do those of a node's coordinate the closure never moves
([`held_positions`](@ref)): its row is zero at every state, so its increment is zero
in every stage of a step and its column multiplies nothing. The residual reads that
position, so its column of partials is not zero, and the passes leave it unseeded
([`ColoredJacobianCache`](@ref)). A layout with radiation rows needs a
`radiation_reach`.
"""
function jacobian_pattern(def::ResidualDefinition)
    transfer = find_kernel(RadiativeTransferKernel, def.kernels)
    pattern = jacobian_pattern(
        def.layout,
        def.setup.topology;
        closure = def.closure,
        reach = _pattern_reach(def),
        reconstruction = find_kernel(RelativeFluxKernel, def.kernels) !== nothing,
        radiation_reach = transfer === nothing ? nothing : radiation_reach(transfer),
    )
    masked = _masked_pattern(pattern, def.setup.mask, def.layout)
    return _held_pattern(masked, _held_unknowns(def))
end

# The reach of the definition's cell rows: two faces under relative fluxes or
# conduction with its cross-diffusion part, one otherwise.
function _pattern_reach(def::ResidualDefinition)
    relative = find_kernel(RelativeFluxKernel, def.kernels) !== nothing
    conduction = find_kernel(ConductionKernel, def.kernels)
    cross =
        conduction !== nothing &&
        !(def.setup.topology isa MeshTopology{1}) &&
        !(conduction isa ConductionKernel{<:TwoPoint})
    return relative || cross ? 2 : 1
end

# The pattern without the off-diagonal entries of the mass rows and columns
# of the components the cells do not hold.
_masked_pattern(pattern, ::Nothing, layout) = pattern
function _masked_pattern(pattern, mask::ComponentMask, layout::StateLayout)
    masked = fill(false, size(pattern, 1))
    for i = 1:n_cells(layout), j = 1:n_components(layout)
        holds(mask, j, i) || (masked[mass_index(layout, i, j)] = true)
    end
    return _diagonal_only(pattern, masked)
end

# The pattern without the off-diagonal entries of the rows and columns `marked`.
function _diagonal_only(pattern::SparseMatrixCSC, marked::AbstractVector{Bool})
    rows, cols, _ = findnz(pattern)
    keep = [r == c || !(marked[r] || marked[c]) for (r, c) in zip(rows, cols)]
    return sparse(rows[keep], cols[keep], trues(count(keep)), size(pattern)...)
end

# The unknowns that keep their initial values throughout a solve: the coordinates of
# the nodes the closure never moves (one flag per unknown), `nothing` where it names
# none. The pattern keeps their diagonal alone.
_held_unknowns(def::ResidualDefinition) =
    _held_unknowns(held_positions(def.closure), def.layout)
_held_unknowns(::Nothing, layout) = nothing
function _held_unknowns(held::AbstractVector{Bool}, layout::StateLayout)
    marked = falses(state_length(layout))
    D = dimension(layout)
    for nd = 1:n_nodes(layout), k = 1:D
        marked[position_index(layout, nd, k)] = held[D*(nd-1)+k]
    end
    return marked
end
_held_pattern(pattern, ::Nothing) = pattern
_held_pattern(pattern, held::AbstractVector{Bool}) = _diagonal_only(pattern, held)

function jacobian_pattern(
    layout::StateLayout,
    topo::MeshTopology;
    closure = nothing,
    reach::Int = 1,
    reconstruction::Bool = false,
    radiation_reach = nothing,
)
    N = n_cells(layout)
    L = state_length(layout)
    D = dimension(layout)
    moving, chi = is_moving(layout), has_chi(layout)
    R = radiation_rows(layout)
    R == 0 ||
        radiation_reach !== nothing ||
        throw(ArgumentError("a layout with radiation rows needs their radiation_reach"))
    multipliers = moving && closure_unknowns(layout) === :multipliers
    correction = closure isa BalanceRowClosure ? closure.correction : NoCorrection()
    adjacency = _adjacency(topo)
    rows = Int[]
    cols = Int[]
    add!(r, c) = (push!(rows, r); push!(cols, c))
    add_positions!(r, nd) =
        for k = 1:D
            add!(r, position_index(layout, nd, k))
        end
    # Under a variable cross section every node velocity reads the lateral rate and
    # every metric the area.
    add_lateral!(r) = (add!(r, area_index(layout)); add!(r, lateral_rate_index(layout)))
    for i = 1:N
        near = _within(adjacency, i, reach)
        for r in _physical_rows(layout, i)
            for k in near, c in _physical_rows(layout, k)
                add!(r, c)
            end
            if moving
                for nd in _nodes_of(topo, near)
                    add_positions!(r, nd)
                end
                if reconstruction && correction isa PrescribedCorrection
                    for nd in topo.cells[i].nodes, k = 1:D
                        add!(r, velocity_index(layout, nd, k))
                    end
                end
            end
            for k = 1:R
                add!(r, radiation_index(layout, i, k))
                add!(r, radiation_index(layout, i + 1, k))
            end
            chi && add!(r, area_index(layout))
        end
    end
    for f = 1:(N+1), kr = 1:R
        r = radiation_index(layout, f, kr)
        add!(r, r)
        g = f + radiation_reach.along[kr]
        1 <= g <= N + 1 && add!(r, radiation_index(layout, g, kr))
        for kc in radiation_reach.same_node[kr]
            add!(r, radiation_index(layout, f, kc))
        end
        for nd = max(1, f-1):min(N+1, f+1)
            moving && add!(r, position_index(layout, nd))
        end
        for k = max(1, f-1):min(N, f), c in cell_rows(layout, k)
            add!(r, c)
        end
        chi && add!(r, area_index(layout))
    end
    if R > 0
        f = radiation_reach.back_face
        for (kr, kc) in radiation_reach.back
            add!(radiation_index(layout, f, kr), radiation_index(layout, f, kc))
        end
    end
    if has_deformation(layout)
        for i = 1:N, b = 1:D, a = 1:D
            r = deformation_index(layout, i, a, b)
            if multipliers
                around = sort!(
                    unique(
                        j for nd in topo.cells[i].nodes for j in adjacency.node_cells[nd]
                    ),
                )
                for j in around
                    add!(r, multiplier_index(layout, j))
                end
                for m in _nodes_of(topo, around)
                    add_positions!(r, m)
                end
                chi && add_lateral!(r)
            else
                for nd in topo.cells[i].nodes, k = 1:D
                    add!(r, velocity_index(layout, nd, k))
                end
            end
        end
    end
    if multipliers
        node_cells = adjacency.node_cells
        for nd = 1:n_nodes(layout)
            around = node_cells[nd]
            for k = 1:D
                r = position_index(layout, nd, k)
                for j in around
                    add!(r, multiplier_index(layout, j))
                end
                for m in _nodes_of(topo, around)
                    add_positions!(r, m)
                end
                chi && add_lateral!(r)
            end
        end
        for i = 1:N
            r = multiplier_index(layout, i)
            around = sort!(unique(j for nd in topo.cells[i].nodes for j in node_cells[nd]))
            for j in around
                add!(r, multiplier_index(layout, j))
            end
            for m in _nodes_of(topo, around)
                add_positions!(r, m)
            end
            for j = 1:n_components(layout)
                add!(r, mass_index(layout, i, j))
            end
            add!(r, energy_index(layout, i))
            chi && add_lateral!(r)
        end
    elseif moving
        _velocity_pattern!(add!, layout, topo, closure, correction, adjacency)
    end
    if chi
        history = Int[]
        for i = 1:N, k = 1:2
            push!(history, history_index(layout, i, k))
        end
        is_history = falses(L)
        is_history[history] .= true
        reached = Set(c for (r, c) in zip(rows, cols) if is_history[r])
        for c in history
            add!(area_index(layout), c)
        end
        add!(area_index(layout), area_index(layout))
        for c in union(reached, history)
            add!(lateral_rate_index(layout), c)
        end
        add!(lateral_rate_index(layout), area_index(layout))
    end
    for r = 1:L
        add!(r, r)
    end
    return sparse(rows, cols, trues(length(rows)), L, L, |)
end

# The cell-to-cell adjacency across faces and the cells around each node.
function _adjacency(topo::MeshTopology)
    N = n_cells(topo)
    neighbours = [Int[] for _ = 1:N]
    for face in topo.faces
        o, nb = face.cells
        nb == 0 && continue
        push!(neighbours[o], nb)
        push!(neighbours[nb], o)
    end
    node_cells = [Int[] for _ = 1:n_nodes(topo)]
    for i = 1:N, nd in topo.cells[i].nodes
        push!(node_cells[nd], i)
    end
    return (; neighbours, node_cells)
end

# The cells within `reach` faces of cell `i`, `i` included, sorted.
function _within(adjacency, i::Int, reach::Int)
    near = [i]
    front = [i]
    for _ = 1:reach
        front = [j for k in front for j in adjacency.neighbours[k] if !(j in near)]
        unique!(front)
        append!(near, front)
    end
    return sort!(near)
end

# The nodes of the cells `cells`, sorted.
_nodes_of(topo::MeshTopology, cells) =
    sort!(unique(nd for i in cells for nd in topo.cells[i].nodes))

# The rows of a cell's block but the multiplier's, which is the closure's: the
# masses, the energy state, the history pair and the deformation gradient.
function _physical_rows(layout::StateLayout, i::Int)
    rows = cell_rows(layout, i)
    multipliers = is_moving(layout) && closure_unknowns(layout) === :multipliers
    return multipliers ? rows[1:(end-1)] : rows
end

# The position and velocity rows of a mesh whose closure's unknowns are the
# node velocities.
function _velocity_pattern!(
    add!,
    layout::StateLayout,
    topo::MeshTopology{1},
    closure,
    correction,
    adjacency,
)
    N = n_cells(layout)
    balance = _balance_cells(closure, N)
    for nd = 1:(N+1)
        add!(position_index(layout, nd), velocity_index(layout, nd))
        r = velocity_index(layout, nd)
        add!(r, position_index(layout, nd))
        k = balance[nd]
        k == 0 && continue
        for m in topo.cells[k].nodes
            add!(r, velocity_index(layout, m))
            add!(r, position_index(layout, m))
        end
        for j = 1:n_components(layout)
            add!(r, mass_index(layout, k, j))
        end
        add!(r, energy_index(layout, k))
        _correction_reach!(add!, r, layout, topo, correction, adjacency, k)
        if has_chi(layout)
            add!(r, area_index(layout))
            add!(r, lateral_rate_index(layout))
        end
    end
    return nothing
end

function _velocity_pattern!(
    add!,
    layout::StateLayout,
    topo::MeshTopology{D},
    closure,
    correction,
    adjacency,
) where {D}
    for nd = 1:n_nodes(layout), k = 1:D
        add!(position_index(layout, nd, k), velocity_index(layout, nd, k))
        r = velocity_index(layout, nd, k)
        add!(r, velocity_index(layout, nd, k))
        if correction isa PrescribedCorrection
            for m = 1:D
                add!(r, position_index(layout, nd, m))
            end
        end
    end
    return nothing
end

# What the balance row `r` of cell `k` reads through the corrections of the
# cell's two nodes: the positions of the nodes of the cells beside it.
_correction_reach!(add!, r, layout::StateLayout, topo, correction, adjacency, k) = nothing
function _correction_reach!(
    add!,
    r,
    layout::StateLayout,
    topo,
    corr::LayerCorrection,
    adjacency,
    k::Int,
)
    near = _within(adjacency, k, 1)
    for nd in _nodes_of(topo, near)
        add!(r, position_index(layout, nd))
    end
    return nothing
end

# The cell whose balance each node's velocity row carries (zero for the pinned
# node, and for every node under a prescribed velocity).
_balance_cells(::Nothing, N) = zeros(Int, N + 1)
function _balance_cells(cl::BalanceRowClosure, N)
    out = zeros(Int, N + 1)
    cl.correction isa PrescribedCorrection && return out
    for k = 1:N
        out[cl.row_node[k]] = k
    end
    return out
end

"""
	dense_rows(layout) -> Vector{Int}

The rows that read every cell of the mesh — the area and lateral-rate rows of a
variable cross section — and are therefore kept out of the column coloring:
one dense row would make every pair of columns conflict.
"""
dense_rows(layout::StateLayout) =
    has_chi(layout) ? [area_index(layout), lateral_rate_index(layout)] : Int[]
