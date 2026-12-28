# ============================================================================
# Column colors of a lattice by a periodic tiling of its cells
# ============================================================================

# On a fixed mesh of more than one dimension two columns share a row exactly
# when their cells lie within the reach of a common cell, that is within twice
# the reach of each other. A coloring of the cells in which every two such
# cells differ gives the column colors `(cell's color − 1) c + (place in the
# cell's block)`, `c` the cells' block width.
#
# On a moving mesh whose closure's unknowns are the cells' multipliers, a cell's row
# also reads the positions of the nodes of the cells within the reach, and no
# multiplier. The nodes take the colors of a tiling of their own, for each of the
# position's components. A multiplier's column shares rows with the other columns of
# the cells around its own nodes alone, so it takes the first of the colors of a cell
# whose color none of those has, and costs no color of its own.

# The periodic tiling of the cells of a lattice of dimension `D` at reach
# `reach`: `K` colors and the weights `w` of the color `mod(w ⋅ index, K)` of
# the cell of zero-based lattice index `index`, or `nothing`. Each is a perfect
# tiling of the unbounded lattice by the cells within the reach of a cell (the
# `K` cells of that stencil take the `K` colors), so any two cells within twice
# the reach of each other differ: `(i + 2j) mod 5` at reach 1 and
# `(i + 5j) mod 13` at reach 2 on quadrilaterals, `(i + 2j + 3k) mod 7` at
# reach 1 on hexahedra.
_cell_tiling(::Val{2}, reach::Int) =
    reach == 1 ? (5, (1, 2)) : reach == 2 ? (13, (1, 5)) : nothing
_cell_tiling(::Val{3}, reach::Int) = reach == 1 ? (7, (1, 2, 3)) : nothing

# The periodic tiling of the nodes of such a lattice, as `_cell_tiling`'s: the colors
# of any two nodes of the cells within the reach of one cell differ. At reach 2 on
# quadrilaterals those are 24 nodes, in rows of 2, 4, 6, 6, 4 and 2, which tile the
# plane; `(3i + 4j) mod 24` gives them the 24 colors.
_node_tiling(::Val{2}, reach::Int) = reach == 2 ? (24, (3, 4)) : nothing
_node_tiling(::Val, ::Int) = nothing

# How many colors on from its own cell's a multiplier takes the color of a cell, at
# reach 2 on quadrilaterals: the 3 × 3 cells about a cell of color 0, whose columns it
# shares rows with, have the colors 0, 1, 4 to 9 and 12 of 13.
const _MULTIPLIER_SHIFT = 2

# The lattice of a mesh whose cells, numbered first index fastest, are joined
# across faces exactly as the cells of an `n₁ × … × n_D` lattice, each
# direction with or without the wrap of a periodic direction: `(dims,
# periodic)`, or `nothing`. The candidate dimensions are read from the first
# cell's neighbours, and each is checked against every cell's neighbours.
function _lattice(topo::MeshTopology{D}) where {D}
    N = n_cells(topo)
    neighbours = [Int[] for _ = 1:N]
    for face in topo.faces
        o, nb = face.cells
        nb == 0 && continue
        push!(neighbours[o], nb)
        push!(neighbours[nb], o)
    end
    foreach(sort!, neighbours)
    steps = sort!(unique!(push!([j - 1 for j in neighbours[1] if j > 1], N)))
    for dims in _candidate_dims(Val(D), N, steps)
        periodic = ntuple(Val(D)) do a
            dims[a] >= 3 && insorted(1 + (dims[a] - 1) * _stride(dims, a), neighbours[1])
        end
        _is_lattice(neighbours, dims, periodic) && return (dims, periodic)
    end
    return nothing
end

_candidate_dims(::Val{2}, N, steps) = [(n, N ÷ n) for n in steps if N % n == 0]
_candidate_dims(::Val{3}, N, steps) =
    [(n, m ÷ n, N ÷ m) for n in steps for m in union(steps, n) if m % n == 0 && N % m == 0]

# The distance in cell numbers between neighbours along direction `a`.
_stride(dims::NTuple{D,Int}, a::Int) where {D} = prod(dims[k] for k = 1:(a-1); init = 1)

# Whether every cell's sorted neighbours are its lattice neighbours.
function _is_lattice(neighbours, dims::NTuple{D,Int}, periodic::NTuple{D,Bool}) where {D}
    expected = Int[]
    cells = CartesianIndices(dims)
    for (cell, near) in enumerate(neighbours)
        empty!(expected)
        index = Tuple(cells[cell])
        for a = 1:D
            stride = _stride(dims, a)
            wrap = (dims[a] - 1) * stride
            if index[a] > 1
                push!(expected, cell - stride)
            elseif periodic[a]
                push!(expected, cell + wrap)
            end
            if index[a] < dims[a]
                push!(expected, cell + stride)
            elseif periodic[a]
                push!(expected, cell - wrap)
            end
        end
        sort!(expected) == near || return false
    end
    return true
end

# The column colors of the tiling `(K, weights)` of the lattice's cells, `c`
# to a cell, and their count, on a fixed mesh.
function _lattice_colors(layout::StateLayout, dims::NTuple{D,Int}, (K, weights)) where {D}
    c = cell_width(layout)
    colors = zeros(Int, state_length(layout))
    cells = CartesianIndices(dims)
    for i = 1:n_cells(layout)
        color = mod(sum(weights .* (Tuple(cells[i]) .- 1)), K)
        for (place, r) in enumerate(cell_rows(layout, i))
            colors[r] = color * c + place
        end
    end
    return colors, K * c
end

# The zero-based index of every node on the lattice of nodes of a lattice of cells of
# dimensions `dims`, from the first cell that holds it: its cell's index, plus one along
# each axis of the reference cell it lies at the far side of.
function _node_indices(topology::MeshTopology{D}, dims::NTuple{D,Int}) where {D}
    index = fill(ntuple(zero, Val(D)), n_nodes(topology))
    placed = falses(n_nodes(topology))
    cells = CartesianIndices(dims)
    for (i, cell) in enumerate(topology.cells), (a, nd) in enumerate(cell.nodes)
        placed[nd] && continue
        placed[nd] = true
        index[nd] = ntuple(k -> cells[i][k] - 1 + ((a - 1) >> (k - 1)) & 1, Val(D))
    end
    return index
end

# The column colors of the tilings of the lattice's cells and nodes on a moving mesh
# with one multiplier per cell, and their count: `K p` for the `p` places of a cell's
# block before the multiplier, which takes the first place of a cell `_MULTIPLIER_SHIFT`
# colors on, then the nodes' colors for each component of the position that some node
# moves in, then under a variable cross section a color for the area. The lateral rate
# takes the color of the first cell's first history unknown: the rows that read the rate
# (the node positions, the multipliers and the deformation gradients) read no history
# unknown, and the two rows that read both are kept out of the coloring. An unknown
# `held` takes no color: it keeps 0.
function _moving_colors(
    layout::StateLayout,
    topology::MeshTopology{D},
    dims::NTuple{D,Int},
    (K, weights),
    (Kn, node_weights),
    held,
) where {D}
    p = cell_width(layout) - 1
    colors = zeros(Int, state_length(layout))
    cells = CartesianIndices(dims)
    for i = 1:n_cells(layout)
        color = mod(sum(weights .* (Tuple(cells[i]) .- 1)), K)
        rows = cell_rows(layout, i)
        for place = 1:p
            colors[rows[place]] = color * p + place
        end
        colors[multiplier_index(layout, i)] = mod(color + _MULTIPLIER_SHIFT, K) * p + 1
    end
    count = K * p
    index = _node_indices(topology, dims)
    for k = 1:D
        moves = [
            nd for nd = 1:n_nodes(layout) if
            held === nothing || !held[position_index(layout, nd, k)]
        ]
        isempty(moves) && continue
        for nd in moves
            colors[position_index(layout, nd, k)] =
                count + 1 + mod(sum(node_weights .* index[nd]), Kn)
        end
        count += Kn
    end
    if has_chi(layout)
        count += 1
        colors[area_index(layout)] = count
        colors[lateral_rate_index(layout)] = colors[history_index(layout, 1, 1)]
    end
    return colors, count
end

# The tiling's column colors on a lattice where they are valid (every column but
# those of the unknowns `held` colored, and no two columns of a color sharing a row of
# `colored`) and optimal (as many as the largest row of `colored`, the lower bound of
# any coloring): the colors and their count, else `nothing`. On a moving mesh the
# closure's unknowns must be the cells' multipliers.
function _tiled_colors(
    colored::SparseMatrixCSC{Bool,Int},
    layout::StateLayout,
    topology::MeshTopology{D},
    reach::Int,
    held = nothing,
) where {D}
    tiling = _cell_tiling(Val(D), reach)
    tiling === nothing && return nothing
    nodes = _node_tiling(Val(D), reach)
    moving = is_moving(layout)
    moving &&
        (nodes === nothing || closure_unknowns(layout) !== :multipliers) &&
        return nothing
    lattice = _lattice(topology)
    lattice === nothing && return nothing
    dims = first(lattice)
    colors, K =
        moving ? _moving_colors(layout, topology, dims, tiling, nodes, held) :
        _lattice_colors(layout, dims, tiling)
    _largest_row(colored) == K && _conflict_free(colored, colors, K, held) || return nothing
    return colors, K
end

# The largest number of stored entries in a row of `pattern`.
function _largest_row(pattern::SparseMatrixCSC)
    entries = zeros(Int, size(pattern, 1))
    for r in rowvals(pattern)
        entries[r] += 1
    end
    return maximum(entries; init = 0)
end

# Whether every column takes one of the `K` colors, and none (0) where it is one of
# the unknowns `held`, and no two columns of a color share a row of `pattern`. A held
# column with a color is refused though its one entry clashes with none: the residual
# reads the unknown, and its partials would add to those of the color's other columns.
function _conflict_free(
    pattern::SparseMatrixCSC,
    colors::Vector{Int},
    K::Int,
    held = nothing,
)
    uncolored(i) = held !== nothing && held[i]
    all(i -> uncolored(i) ? colors[i] == 0 : 1 <= colors[i] <= K, eachindex(colors)) ||
        return false
    start = zeros(Int, K + 1)
    for c in colors
        c == 0 || (start[c+1] += 1)
    end
    start[1] = 1
    cumsum!(start, start)
    by_color = Vector{Int}(undef, length(colors))
    next = start[1:K]
    for (col, c) in enumerate(colors)
        c == 0 && continue
        by_color[next[c]] = col
        next[c] += 1
    end
    stamp = zeros(Int, size(pattern, 1))
    rows = rowvals(pattern)
    for c = 1:K, m = start[c]:(start[c+1]-1), k in nzrange(pattern, by_color[m])
        stamp[rows[k]] == c && return false
        stamp[rows[k]] = c
    end
    return true
end
