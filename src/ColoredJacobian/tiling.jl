# ============================================================================
# Column colors of a lattice by a periodic tiling of its cells
# ============================================================================

# On a fixed mesh of more than one dimension two columns share a row exactly
# when their cells lie within the reach of a common cell, that is within twice
# the reach of each other. A coloring of the cells in which every two such
# cells differ gives the column colors `(cell's color − 1) c + (place in the
# cell's block)`, `c` the cells' block width.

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
# to a cell, and their count. A row outside every cell's block (the node rows
# and the closure's rows of a moving mesh) takes no color: it keeps 0.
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

# The tiling's column colors on a lattice where they are valid (every column
# colored, and no two columns of a color sharing a row of `colored`) and optimal
# (as many as the largest row of `colored`, the lower bound of any coloring):
# the colors and their count, else `nothing`. A moving mesh's node rows take no
# color, so a moving mesh keeps the greedy coloring.
function _tiled_colors(
    colored::SparseMatrixCSC{Bool,Int},
    layout::StateLayout,
    topology::MeshTopology{D},
    reach::Int,
) where {D}
    tiling = _cell_tiling(Val(D), reach)
    tiling === nothing && return nothing
    lattice = _lattice(topology)
    lattice === nothing && return nothing
    colors, K = _lattice_colors(layout, first(lattice), tiling)
    _largest_row(colored) == K && _conflict_free(colored, colors, K) || return nothing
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

# Whether every column takes one of the `K` colors and no two columns of a
# color share a row of `pattern`.
function _conflict_free(pattern::SparseMatrixCSC, colors::Vector{Int}, K::Int)
    all(c -> 1 <= c <= K, colors) || return false
    start = zeros(Int, K + 1)
    for c in colors
        start[c+1] += 1
    end
    start[1] = 1
    cumsum!(start, start)
    by_color = Vector{Int}(undef, length(colors))
    next = start[1:K]
    for (col, c) in enumerate(colors)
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
